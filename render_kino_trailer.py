"""Blender 4.5: blender -b --factory-startup --python-exit-code 1 -P render_kino_trailer.py
Append -- --preview-stills for four uncaptained camera negatives only.
Full delivery requires ffmpeg with drawtext, libx264 and AAC on PATH.
"""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import wave

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parent
QA = ROOT / "qa"
FRAMES = QA / "kino_frames"
PREVIEW = "--" in sys.argv and "--preview-stills" in sys.argv[sys.argv.index("--")+1:]
FPS = 24
PACKS = ("pine_flat", "walnut_flat", "ponderosa_bark", "cellular_pine_4mm",
         "spalted_maple_cellular_4mm", "spalted_maple_macro_2k")


def link(data):
    obj = bpy.data.objects.new(data.name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def studio():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    r = s.render
    r.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    if not any(d.type == "OPTIX" and d.use for d in prefs.devices):
        raise RuntimeError("No OptiX device available")
    c = s.cycles
    c.device = "GPU"
    c.samples = 24
    c.use_adaptive_sampling = False
    c.max_bounces = 4
    c.use_denoising = True
    c.denoiser = "OPTIX"
    c.sample_clamp_indirect = 3
    r.use_persistent_data = not PREVIEW
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 804, 100
    r.fps = FPS
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.compression = 12
    s.frame_start, s.frame_end = 0, 383
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.world = bpy.data.worlds.new("Night")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs[0].default_value = (.024,.032,.046,1)
    s.camera = link(bpy.data.cameras.new("Macro"))
    cam = s.camera.data
    cam.clip_start = .001
    cam.sensor_width = 36
    cam.dof.use_dof = True
    cam.dof.aperture_blades = 11
    return s


def finish(folder):
    mat = bpy.data.materials.new(folder.name if folder else "Honed slate")
    mat.use_nodes = True
    tree = mat.node_tree
    new, wire = tree.nodes.new, tree.links.new
    bs = tree.nodes["Principled BSDF"].inputs
    if not folder:
        bs["Base Color"].default_value = (.015,.019,.023,1)
        bs["Roughness"].default_value = .78
        return mat

    def texture(name):
        node = new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(folder / (name+".png")))
        node.image.colorspace_settings.name = "sRGB" if name == "basecolor" else "Non-Color"
        node.extension = "REPEAT" if folder.name == PACKS[2] else "EXTEND"
        return node.outputs[0]

    mix = new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = .18
    wire(texture("basecolor"), mix.inputs[1])
    wire(texture("ao"), mix.inputs[2])
    wire(mix.outputs[0], bs["Base Color"])
    wire(texture("roughness"), bs["Roughness"])
    normal = new("ShaderNodeNormalMap")
    normal.inputs["Strength"].default_value = .12 if "cellular" in folder.name else .32
    wire(texture("normalGL"), normal.inputs["Color"])
    wire(normal.outputs[0], bs["Normal"])
    if folder.name != PACKS[2]:
        split = new("ShaderNodeSeparateColor")
        wire(texture("anisotropy"), split.inputs[0])
        wire(split.outputs[0], bs["Anisotropic Rotation"])
        wire(split.outputs[1], bs.get("Anisotropic IOR Level") or bs["Anisotropic"])
        tangent = new("ShaderNodeTangent")
        tangent.direction_type = "UV_MAP"
        tangent.uv_map = "Grain"
        wire(tangent.outputs[0], bs["Tangent"])
    if folder.name == PACKS[5]:
        bs["Coat Weight"].default_value = .22
        bs["Coat Roughness"].default_value = .24
    return mat


def surface(mat, xyz, uv):
    # Row-major quad lattice. Preserve the measured relief in the actual mesh.
    rows, cols = xyz.shape[:2]
    base = np.arange(rows*cols, dtype=np.int32).reshape(rows,cols)[:-1,:-1]
    ids = (base[...,None] + np.array([0,1,cols+1,cols],np.int32)).ravel()
    mesh = bpy.data.meshes.new(mat.name)
    mesh.vertices.add(rows*cols)
    mesh.vertices.foreach_set("co", np.ascontiguousarray(xyz,np.float32).ravel())
    mesh.loops.add(ids.size)
    mesh.loops.foreach_set("vertex_index", ids)
    mesh.polygons.add(ids.size//4)
    mesh.polygons.foreach_set("loop_start", np.arange(0,ids.size,4,dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(ids.size//4,bool))
    mesh.update(calc_edges=True)
    if uv is not None:
        layer = mesh.uv_layers.new(name="Grain")
        layer.data.foreach_set("uv", uv.reshape(-1,2)[ids].ravel())
    mesh.materials.append(mat)
    return link(mesh)


def milled(mat, w, h, relief, u, v, profile):
    # Run the perimeter through successive eased arrises, fascia and bottom return.
    n = len(profile)
    x, y = (u-.5)*w, (v-.5)*h
    z = np.pad(relief,n,mode="edge")
    for i,(reach,drop) in enumerate(profile,1):
        x = np.r_[(u[0]-.5)*w-reach,x,(u[-1]-.5)*w+reach]
        y = np.r_[(v[0]-.5)*h-reach,y,(v[-1]-.5)*h+reach]
        k = n-i
        z[[k,-1-k],k:z.shape[1]-k] -= drop
        z[k+1:z.shape[0]-k-1,[k,-1-k]] -= drop
    xx, yy = np.meshgrid(x,y)
    uv = np.stack(np.meshgrid(np.pad(u,n,mode="edge"),np.pad(v,n,mode="edge")),axis=-1)
    return surface(mat,np.stack((xx,yy,z),axis=-1),uv.astype(np.float32))


def specimen(index):
    folder = ROOT / "out" / PACKS[index]
    meta = json.loads((folder/"metadata.json").read_text())
    recipe = meta.get("recipe",meta)
    micro = index in (3,4)
    # Microscope stage is enlarged uniformly 100x for Cycles precision and optics.
    unit = .1 if micro else .001
    lo, hi = meta["height_mm_range"]
    im = bpy.data.images.load(str(folder/"height16.png"))
    im.colorspace_settings.name = "Non-Color"
    nx, ny = im.size
    pixels = np.empty(len(im.pixels),np.float32)
    im.pixels.foreach_get(pixels)
    field = pixels.reshape(ny,nx,-1)[:,:,0]
    bpy.data.images.remove(im)
    step = 1 if index == 2 else (2 if PREVIEW else 1)
    if micro:
        xs, ys = slice(256,1792,step), slice(384,1664,step)
    elif index == 2:
        xs, ys = slice(None,None,step), slice(640,1409,step)
    else:
        xs = ys = slice(None,None,step)
    u = (np.arange(nx,dtype=np.float32)[xs]+.5)/nx
    v = (np.arange(ny,dtype=np.float32)[ys]+.5)/ny
    z = (lo+(hi-lo)*field[ys,xs])*unit*(4.5 if index in (3,4) else 1)
    mat = finish(folder)
    if index == 2:
        # Duplicate the rear meridian for the UV seam. Taper and buttress
        # fluting belong to the bole, independent of the cork displacement.
        U,V = np.meshgrid(np.r_[u,u[0]+np.float32(1)],v)
        a = (U-.5)*math.tau
        H = (V-.5)*recipe["trunk_height_mm"]*unit
        R = recipe["trunk_circumference_mm"]*unit/math.tau
        radius = R*(1-.052*H+.022*np.cos(3*a+1.4*H)+.009*np.sin(7*a-3*H))
        radius += np.column_stack((z,z[:,0]))
        xyz = np.stack((radius*np.sin(a),-radius*np.cos(a),H),axis=-1)
        return surface(mat,xyz,np.stack((U,V),axis=-1).astype(np.float32))
    if micro:
        width = unit*meta["fov_mm"]
        return milled(mat,width,width,z,u,v,[(.0001,.0003),(.0001,.048)])
    obj = milled(mat,recipe["width_mm"]*unit,recipe["height_mm"]*unit,z,u,v,
                 [(.00035,.00008),(.0006,.00035),(.0007,.0007),(.0007,.009),(.0003,.0095)])
    if index in (0,1):
        obj.location.y = (.0625 if index == 1 else -.0625)
    return obj


def aim(obj, position, target):
    obj.location = position
    obj.rotation_euler = (Vector(target)-Vector(position)).to_track_quat("-Z","Y").to_euler()


def lamp(name, color, power, width, length=None):
    d = bpy.data.lights.new(name,"AREA" if length else "SPOT")
    d.energy, d.color = power, color
    if length:
        d.shape = "RECTANGLE"
        d.size, d.size_y = width,length
    else:
        d.spot_size, d.spot_blend, d.shadow_soft_size = 1.05,.82,width
    return link(d)


def stage(beat):
    s = studio()
    if beat == 1:
        axis = np.array([0.,1.],np.float32)
        slab = milled(finish(None),.34,.31,np.zeros((2,2)),axis,axis,
                      [(.001,.0003),(.002,.002),(.002,.023),(-.003,.026)])
        slab.location.z = -.0098
        specimen(0)
    specimen(beat)
    if beat == 2:
        s.view_settings.exposure = -0.45
        key = lamp("Sun break",(1,.52,.22),11.5,.028)
        aim(lamp("Forest sky",(.46,.68,.78),.35,.32,.4),(-.23,-.36,.15),(0,-.14,0))
    else:
        micro = beat in (3,4)
        key = lamp("Blade",(1,.54,.18) if micro else (1,.80,.58),
                   3.8 if micro else 0.34,.24,.032 if micro else .024)
        aim(lamp("Bounce",(.62,.76,1),0.45 if micro else 0.08,.36,.28),(-.15,-.13,.29),(0,0,0))
        aim(lamp("Edge",(1,.66,.37),0.75 if micro else 0.16,.15,.045),(.22,.03,.095),(0,0,0))
    return s,key


def compose(s,key,beat,t):
    cam = s.camera
    p = .65*t+.35*t*t*(3-2*t)
    q = p-.5
    if beat == 2:
        target = (.038*q,-.144,.18*q)
        eye = (.086-.055*p,-.443,.18*q-.044)
        aim(key,(.294,-.218,.18*q+.12),(.035,-.138,.18*q))
        lens,stop,rack = 90,5.6,-.003
    else:
        if beat in (3,4):
            target = (.068*q,.018*math.sin(math.pi*q),.002 if beat==3 else 0)
            offset = Vector((.051,-.218,.307))
            source = (-.255,.14+.14*q,.073+.026*p)
            lens,stop,rack = 78,9, .005*q
        else:
            gallery = beat==5
            target = ((.057 if gallery else .085)*q, (.006 if gallery else .032)*q,0)
            offset = Vector((.072,-.195,.168 if gallery else .148))
            source = (-.086+.26*q,.215,.165+.035*q)
            lens,stop = 85, 5.6 if gallery else 4.5
            rack = (.008 if gallery else .018)*math.sin(math.pi*q)
        eye = Vector(target)+offset
        aim(key,source,target)
    aim(cam,eye,target)
    cam.data.lens = lens
    cam.data.dof.aperture_fstop = stop
    cam.data.dof.focus_distance = (Vector(eye)-Vector(target)).length+rack


def soundtrack(path):
    rate = 48000
    t = np.arange(16*rate)/rate
    stereo = np.zeros((len(t),2))
    rng = np.random.default_rng(747)
    tau = math.tau
    # Slowly beating D2 and A2, with the upper voices entering over the cut.
    for root,gain,start,pan in [(73.416,.86,0,-.18),(73.56,.42,0,.24),
                                (110,.48,2,.34),(146.83,.28,6,-.42),
                                (220,.19,10,.22),(293.66,.11,13,-.28)]:
        env = np.sin(np.clip((t-start)/2.8,0,1)*math.pi/2)**2
        phase = tau*root*t+.16*np.sin(tau*.36*t+pan)+.014*np.sin(tau*4.7*t)
        voice = np.zeros_like(t)
        for n,weight in enumerate((1,.62,.32,.16,.13,.08,.036,.021),1):
            bow = .8+.2*np.cos(tau*(.09+.013*n)*t+rng.uniform(0,tau))
            voice += weight*bow*np.sin(n*phase+rng.uniform(0,tau))
        stereo += (gain*env*voice)[:,None]*np.array([1-pan,1+pan])
    # Inharmonic soundboard modes with a soft reverse attack and damped tail.
    for beat,pan in [(3.96,-.32),(7.99,.38),(11.98,-.26),(14,.16)]:
        x = t-beat
        for hz,decay in [(98,1.35),(196.6,.95),(317,.76),(529,.5),(841,.27)]:
            env = np.exp(np.minimum(x,0)*2.7-np.maximum(x,0)/decay)
            mode = env*np.sin(tau*hz*x+rng.uniform(0,tau))*(98/hz)**.75
            stereo += .52*mode[:,None]*np.array([1-pan,1+pan])
    for delay,level in [(.051,.16),(.113,.12),(.217,.08),(.361,.05)]:
        k = round(delay*rate)
        stereo[k:] += level*stereo[:-k,::-1]
    stereo *= (np.sin(np.clip(np.minimum(t/1.3,(16-t)/1.55),0,1)*math.pi/2)**2)[:,None]
    with wave.open(str(path),"wb") as wav:
        wav.setparams((2,2,rate,0,"NONE","not compressed"))
        wav.writeframes((stereo*(28000/np.max(np.abs(stereo)))).astype("<i2").tobytes())


def deliver(ffmpeg, font):
    wav = QA/"kino_score.wav"
    soundtrack(wav)
    filters = ["pad=1920:1080:0:138:black","setsar=1",
               "fade=in:s=0:n=10","fade=out:s=362:n=9"]

    def type_line(label,size,y,start,end,ramp,opacity):
        alpha = f"clip(min((n-{start})/{ramp},({end}-n)/{ramp}),0,1)*{opacity}"
        filters.append(f"drawtext=fontfile='{font.name}':text='{label}':fontsize={size}:"
                       f"fontcolor=0xF7F2E9:x=(w-tw)/2:y={y}-th/2:alpha='{alpha}'")

    type_line("S I M U L A T U R E",32,539,2,53,13,.92)
    for label,start,end in [
        ("LIVING TIMBER",52,94),
        ("HOOP-STRESS BARK",101,188),
        ("CELLULAR ANATOMY   /   1.95 µm/px",197,284),
        ("MICROBIOLOGICAL SPALTING",291,359),
    ]:
        type_line(label,19,1007,start,end,7,.74)
    type_line("SIMULATURE",54,540,369,389,5,1)
    subprocess.run([ffmpeg,"-hide_banner","-loglevel","warning","-y",
                    "-framerate","24","-start_number","0","-i",str(FRAMES/"%04d.png"),
                    "-i",str(wav),"-vf",",".join(filters),"-t","16",
                    "-c:v","libx264","-preset","slow","-crf","15","-pix_fmt","yuv420p",
                    "-c:a","aac","-b:a","256k","-movflags","+faststart",
                    str(QA/"Simulature_Kino_Trailer_1080p.mp4")],
                   cwd=font.parent,check=True)


def main():
    start = time.perf_counter()
    destination = QA/"kino_preview" if PREVIEW else FRAMES
    destination.mkdir(parents=True,exist_ok=True)
    if not PREVIEW:
        ffmpeg = shutil.which("ffmpeg")
        font = Path("C:/Windows/Fonts/segoeui.ttf")
        if not ffmpeg or not font.is_file():
            raise RuntimeError("Full delivery needs ffmpeg on PATH and Windows Segoe UI")
    # Beat four cuts from the microscope to the oil finish at frame 336.
    heroes = {1:34,2:150,3:241,5:359}
    for beat,(first,count) in enumerate([(0,96),(96,96),(192,96),(288,48),(336,48)],1):
        if PREVIEW and beat not in heroes:
            continue
        scene,key = stage(beat)
        for frame in ([heroes[beat]] if PREVIEW else range(first,first+count)):
            scene.frame_set(frame)
            compose(scene,key,beat,(frame-first)/(count-1))
            name = f"shot_{min(beat,4)}.png" if PREVIEW else f"{frame:04d}.png"
            scene.render.filepath = str(destination/name)
            if "FINISHED" not in bpy.ops.render.render(write_still=True):
                raise RuntimeError(f"Render cancelled at frame {frame}")
    if not PREVIEW:
        deliver(ffmpeg,font)
    print(f"Kino complete in {time.perf_counter()-start:.1f}s")


if __name__ == "__main__":
    main()
