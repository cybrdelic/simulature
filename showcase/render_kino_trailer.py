"""Blender 4.5: blender -b --factory-startup --python-exit-code 1 -P render_kino_trailer.py
Append -- --preview-stills for five captioned hero stills only.
Full delivery requires ffmpeg with drawtext, libx264 and AAC on PATH.
"""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import re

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
    if "cellular" in folder.name:
        bs["Specular IOR Level"].default_value = .20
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
    step = 1
    if micro:
        xs, ys = slice(256,1792,step), slice(384,1664,step)
    elif index == 2:
        xs, ys = slice(None,None,step), slice(640,1409,step)
    else:
        xs = ys = slice(None,None,step)
    u = (np.arange(nx,dtype=np.float32)[xs]+.5)/nx
    v = (np.arange(ny,dtype=np.float32)[ys]+.5)/ny
    z = (lo+(hi-lo)*field[ys,xs])*unit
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
                 [(.000045,.000015),(.000075,.000045),(.00009,.00009),(.00009,.009),(.00003,.0095)])
    if index in (0,1):
        obj.location.y = (1 if index == 1 else -1) * (recipe["height_mm"]*unit*(1-1/ny)/2 + .00009)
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
        s.cycles.samples = 32 if PREVIEW else 48
        sky = s.world.node_tree.nodes["Background"].inputs
        sky[0].default_value = (.73,.85,1,1)
        sky[1].default_value = .82
        # A muted backdrop at the silhouette, independent of skylight energy.
        tree = s.world.node_tree
        path = tree.nodes.new("ShaderNodeLightPath")
        backdrop = tree.nodes.new("ShaderNodeMixRGB")
        backdrop.inputs[1].default_value = sky[0].default_value
        backdrop.inputs[2].default_value = (.016,.024,.020,1)
        tree.links.new(path.outputs["Is Camera Ray"],backdrop.inputs[0])
        tree.links.new(backdrop.outputs[0],sky[0])
        sun = bpy.data.lights.new("Afternoon", "SUN")
        sun.color, sun.energy, sun.angle = (1,.91,.78), 3.1, math.radians(3)
        key = link(sun)
        aim(key,(.82,-.44,.54),(0,0,0))
        aim(lamp("Open sky",(.78,.89,1),2.6,.65,.7),(-.42,-.38,.29),(0,-.14,0))
    elif beat in (3,4):
        s.world.node_tree.nodes["Background"].inputs[0].default_value = (.55,.56,.58,1)
        key = lamp("Epi",(1,.97,.92),3.6 if beat==3 else 2.2,.4,.38)
    else:
        key = lamp("Softbox",(1,.94,.85),.65 if beat==1 else .39,.26,.16)
        aim(lamp("Bounce",(.83,.91,1),.23,.36,.28),(-.15,-.13,.29),(0,0,0))
        aim(lamp("Rim",(1,.88,.70),.36,.19,.045),(.18,.07,.09),(0,0,0))
    return s,key


def compose(s,key,beat,t):
    cam = s.camera
    q = .65*t+.35*t*t*(3-2*t)-.5
    if beat == 2:
        target = (.008*q,-.144,.16*q)
        eye = (.052-.040*q,-.610,.16*q-.024)
        lens,stop = 58,8
    else:
        if beat in (3,4):
            # Target emergent cambial growth-ring transition (Beat 3) & living hyphae vessel-collision zone (Beat 4a)
            if beat == 3:
                target = (-.038+.042*q,-.012+.008*q,0)
                offset = (0,-.058,.345)
            else:
                target = (-.020+.024*q,-.010+.012*q,0)
                offset = (0,-.028,.215)
            source = (-.055,.074,.30)
            lens,stop = 78,11
        else:
            if beat == 5:
                target = (.021+.021*q,.012+.004*q,0)
                offset = (.005,-.026,.318)
            else:
                target = (.062*q,.003*q,0)
                offset = (.018,-.033,.355)
            source = (-.115+.12*q,.128,.215)
            lens,stop = 85,8
        eye = Vector(target)+Vector(offset)
        aim(key,source,target)
    aim(cam,eye,target)
    cam.data.lens = lens
    cam.data.dof.aperture_fstop = stop
    cam.data.dof.focus_distance = (Vector(eye)-Vector(target)).length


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
        # Upper partials and band-limited bow friction.
        for n in range(math.ceil(2050/root), math.floor(4700/root)+1):
            voice += .012*(2050/(n*root))*np.sin(n*phase+rng.uniform(0,tau))
        freq = np.fft.rfftfreq(len(t),1/rate)
        friction = np.fft.rfft(rng.standard_normal(len(t)))
        voice += .024*np.fft.irfft(friction*np.exp(-((freq-3200)/1350)**2))
        stereo += (gain*env*voice)[:,None]*np.array([1-pan,1+pan])
    # Inharmonic soundboard modes with a soft reverse attack and damped tail.
    for beat,pan in [(3.96,-.32),(7.99,.38),(11.98,-.26),(14,.16)]:
        x = t-beat
        for hz,decay in [(98,1.35),(196.6,.95),(317,.76),(529,.5),(841,.27)]:
            env = np.exp(np.minimum(x,0)*2.7-np.maximum(x,0)/decay)
            mode = env*np.sin(tau*hz*x+rng.uniform(0,tau))*(98/hz)**.75
            stereo += .52*mode[:,None]*np.array([1-pan,1+pan])
        attack = np.maximum(x,0)
        tap = sum(np.sin(tau*f*attack)*np.exp(-attack/d)
                  for f,d in [(1140,.062),(2340,.034),(3510,.021),(5160,.012)])
        stereo += .115*tap[:,None]*np.array([1-pan,1+pan])
    for delay,level in [(.051,.16),(.113,.12),(.217,.08),(.361,.05)]:
        k = round(delay*rate)
        stereo[k:] += level*stereo[:-k,::-1]
    stereo *= (np.sin(np.clip(np.minimum(t/1.3,(16-t)/1.55),0,1)*math.pi/2)**2)[:,None]
    # Two-pass integrated loudness measurement and true peak limiting.
    raw = stereo.astype("<f4").tobytes()
    cmd = [shutil.which("ffmpeg"),"-hide_banner","-y","-f","f32le","-ar",str(rate),
           "-ac","2","-i","pipe:0","-af"]
    norm = "loudnorm=I=-14:TP=-1.5:LRA=11"
    report = subprocess.run(cmd+[norm+":print_format=json","-f","null","-"],
                            input=raw,stderr=subprocess.PIPE,check=True).stderr.decode()
    m = json.loads(report[report.rindex("{"):report.rindex("}")+1])
    for k in ("I","TP","LRA","thresh"):
        norm += f":measured_{k}=" + m["input_"+k.lower()]
    norm += ":linear=true:offset="+m["target_offset"]
    subprocess.run(cmd+[norm,"-ar",str(rate),"-c:a","pcm_s24le",str(path)],input=raw,check=True)


def titles(font,frame=None):
    filters = ["pad=1920:1080:0:138:black","setsar=1",
               "fade=in:s=0:n=10","fade=out:s=362:n=9"]

    def type_line(label,size,y,start,end,ramp,opacity):
        alpha = f"clip(min((n-{start})/{ramp},({end}-n)/{ramp}),0,1)*{opacity}"
        filters.append(f"drawtext=fontfile='{font.name}':text='{label}':fontsize={size}:"
                       f"fontcolor=0xF7F2E9:x=(w-tw)/2:y={y}-th/2:alpha='{alpha}'")

    type_line("S I M U L A T U R E",32,69,0,91,9,.94)
    for label,start,end in [
        ("WALNUT & SCOTS PINE",0,96),
        ("PONDEROSA PINE BARK",96,192),
        ("SCOTS PINE  ·  TRANSVERSE SECTION  (4 mm FOV)",192,288),
        ("SPALTED MAPLE  ·  CELLULAR MICROBIOLOGY",288,336),
        ("SPALTED SUGAR MAPLE  ·  240 mm PLANK",336,370),
    ]:
        type_line(label,24,1011,start,end,6,.90)
    type_line("SIMULATURE",54,540,370,389,5,1)
    if frame is not None:
        # Still frames have no timeline, evaluate title opacity at hero time.
        filters = [re.sub(r"\bn\b",str(frame),f) for f in filters if not f.startswith("fade")]
    return ",".join(filters)


def deliver(ffmpeg,font):
    wav = QA/"kino_score.wav"
    soundtrack(wav)
    subprocess.run([ffmpeg,"-hide_banner","-loglevel","warning","-y",
                    "-framerate","24","-start_number","0","-i",str(FRAMES/"%04d.png"),
                    "-i",str(wav),"-vf",titles(font),"-t","16",
                    "-c:v","libx264","-preset","slow","-crf","15","-pix_fmt","yuv420p",
                    "-c:a","aac","-b:a","256k","-movflags","+faststart",
                    str(QA/"Simulature_Kino_Trailer_1080p.mp4")],
                   cwd=font.parent,check=True)


def main():
    start = time.perf_counter()
    destination = QA/"kino_preview" if PREVIEW else FRAMES
    destination.mkdir(parents=True,exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    font = Path("C:/Windows/Fonts/segoeui.ttf")
    if not ffmpeg or not font.is_file():
        raise RuntimeError("Titles need ffmpeg on PATH and Windows Segoe UI")
    # Beat four cuts from the microscope to the oil finish at frame 336.
    heroes = {1:34,2:150,3:241,4:311,5:359}
    for beat,(first,count) in enumerate([(0,96),(96,96),(192,96),(288,48),(336,48)],1):
        scene,key = stage(beat)
        for frame in ([heroes[beat]] if PREVIEW else range(first,first+count)):
            scene.frame_set(frame)
            compose(scene,key,beat,(frame-first)/(count-1))
            name = "shot_"+("1","2","3","4a","4b")[beat-1]+".png" if PREVIEW else f"{frame:04d}.png"
            negative = destination/(".negative.png" if PREVIEW else name)
            scene.render.filepath = str(negative)
            if "FINISHED" not in bpy.ops.render.render(write_still=True):
                raise RuntimeError(f"Render cancelled at frame {frame}")
            if PREVIEW:
                subprocess.run([ffmpeg,"-v","error","-y","-i",str(negative),"-vf",
                                titles(font,frame),"-frames:v","1",str(destination/name)],
                               cwd=font.parent,check=True)
                negative.unlink()
    if not PREVIEW:
        deliver(ffmpeg,font)
    print(f"Kino complete in {time.perf_counter()-start:.1f}s")


if __name__ == "__main__":
    main()
