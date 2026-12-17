"""Headless Blender 4.5. Run with -- --mode wood|bark|suite --out qa/raw."""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


ROOT = Path(__file__).resolve().parents[2]


def studio(w, h, span, bark=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"
    scene.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
    print("Cycles", scene.cycles.device, flush=True)
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 3
    scene.cycles.sample_clamp_direct = 3.0
    scene.cycles.sample_clamp_indirect = 2.0
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Diffuse fill")
    scene.world.use_nodes = True
    nt = scene.world.node_tree
    bg = nt.nodes["Background"]
    bg.inputs[0].default_value = (.25,.265,.29,1) if bark else (.105,.105,.105,1)
    dark = nt.nodes.new("ShaderNodeMixRGB")
    dark.inputs[1].default_value = bg.inputs[0].default_value
    dark.inputs[2].default_value = (.012,.013,.015,1)
    nt.links.new(nt.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"],dark.inputs[0])
    nt.links.new(dark.outputs[0],bg.inputs[0])
    light = bpy.data.lights.new("Soft rake","SUN")
    light.energy = 4.6 if bark else 4.15
    light.angle = .24
    key = bpy.data.objects.new("Key",light)
    scene.collection.objects.link(key)
    key.rotation_euler = Vector((.82,-.45,-.72) if bark else (.25,-.72,-.72)).to_track_quat("-Z","Y").to_euler()
    cam = bpy.data.cameras.new("Orthographic inspection")
    cam.type = "ORTHO"
    cam.ortho_scale = span
    scene.camera = bpy.data.objects.new("Camera",cam)
    scene.collection.objects.link(scene.camera)
    scene.camera.location.z = 3
    return scene


def material(folder, scan=False, clay=False):
    m = bpy.data.materials.new(folder.name)
    m.use_nodes = True
    nt = m.node_tree
    bs = nt.nodes["Principled BSDF"]
    def texture(filename, data=True):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(filename),check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
        tex.extension = "REPEAT" if bark else "EXTEND"
        return tex.outputs[0]

    bark = not scan and "trunk_height_mm" in json.loads((folder/"metadata.json").read_text())["recipe"]
    if not clay:
        nt.links.new(texture(folder if scan else folder/"basecolor.png",False),bs.inputs["Base Color"])
    if scan:
        bs.inputs["Roughness"].default_value = .32
        return m
    bounds = json.loads((folder/"metadata.json").read_text())["height_mm_range"]
    m.displacement_method = "DISPLACEMENT"
    d = nt.nodes.new("ShaderNodeDisplacement")
    d.inputs["Midlevel"].default_value = -bounds[0]/(bounds[1]-bounds[0])
    d.inputs["Scale"].default_value = (bounds[1]-bounds[0])*.001
    nt.links.new(texture(folder/"height16.png"),d.inputs["Height"])
    nt.links.new(d.outputs[0],nt.nodes["Material Output"].inputs["Displacement"])
    if clay:
        bs.inputs["Base Color"].default_value = (.34,.34,.34,1)
        bs.inputs["Roughness"].default_value = .76
        return m
    nt.links.new(texture(folder/"roughness.png"),bs.inputs["Roughness"])
    normal = nt.nodes.new("ShaderNodeNormalMap")
    normal.inputs["Strength"].default_value = .38 if bark else .36
    nt.links.new(texture(folder/"normalGL.png"),normal.inputs["Color"])
    nt.links.new(normal.outputs[0],bs.inputs["Normal"])
    if not bark:
        rgb = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(texture(folder/"anisotropy.png"),rgb.inputs[0])
        nt.links.new(rgb.outputs[0],bs.inputs["Anisotropic Rotation"])
        nt.links.new(rgb.outputs[1],bs.inputs["Anisotropic"])
        tangent = nt.nodes.new("ShaderNodeTangent")
        tangent.direction_type = "UV_MAP"
        nt.links.new(tangent.outputs[0],bs.inputs["Tangent"])
    return m


def surface(mat, width, height, nx, ny, center=(0,0), repeats=1, trunk=False,
            uv_bounds=(0,0,1,1)):
    """Indexed sawn surface or welded tapered bole, independent per-loop UVs."""
    n = nx if trunk else nx+1
    u,v = np.meshgrid(np.arange(n)/nx,np.arange(ny+1)/ny)
    y = height*(v-.5)+center[1]
    if trunk:
        a = 2*math.pi*u
        r = width/(2*math.pi)*(1-.083*(v-.5)+.023*np.cos(5*a+.66*v)
                              +.017*np.sin(3*a-.82*v)+.042*np.exp(-11*v))
        x = r*np.sin(a)+.012*(v-.5)**2
        z = r*np.cos(a)
    else:
        x,z = width*(u-.5)+center[0], np.zeros_like(y)
    co = np.stack((x,y,z),-1).astype('f')
    i = np.arange(n*ny,dtype='i').reshape(ny,n)[:,:nx]
    j = np.where(i%n==n-1,i-n+1,i+1)
    corners = np.stack((i,j,j+n,i+n),-1).astype('i')
    a,b,c,d = uv_bounds
    uv = np.stack((a+(c-a)*u,b+(d-b)*v),-1).astype('f').reshape(-1,2)[corners]
    if trunk:
        uv[:,-1,1:3,0] = 1
    mesh = bpy.data.meshes.new(mat.name)
    mesh.vertices.add(n*(ny+1))
    mesh.vertices.foreach_set("co",co.ravel())
    mesh.loops.add(corners.size)
    mesh.loops.foreach_set("vertex_index",corners.ravel())
    mesh.polygons.add(nx*ny)
    mesh.polygons.foreach_set("loop_start",np.arange(0,corners.size,4,dtype='i'))
    mesh.polygons.foreach_set("use_smooth",np.ones(nx*ny,dtype=bool))
    mesh.update(calc_edges=True)
    mesh.uv_layers.new().data.foreach_set("uv",(uv*repeats).ravel())
    ob = bpy.data.objects.new(mat.name,mesh)
    bpy.context.scene.collection.objects.link(ob)
    mesh.materials.append(mat)
    return ob


def save(scene,name):
    scene.render.filepath = str(args.out/(name+".png"))
    bpy.ops.render.render(write_still=True)


def wood():
    # Pixel-aligned atlas. Two 664 x 249 samples at the same physical scale.
    unit = .24/664
    scene = studio(1344,945,1344*unit)
    left,right = -340*unit,340*unit
    top = (945/2-249/2)*unit
    surface(material(root/"pine_flat"),.24,.09,762,286,(left,top),uv_bounds=(0,.125,1,.875))
    surface(material(ROOT.parent/"genesis01/scan-crop.png",scan=True),.24,.09,2,2,(right,top))
    surface(material(root/"pine_quarter"),.24,.12,762,381,(left,(-945/2+348+166)*unit))
    surface(material(root/"walnut_flat"),.24,.12,762,381,(left,(-945/2+166)*unit))
    surface(material(root/"pine_end"),.24,.24,762,762,(right,(-945/2+332)*unit))
    save(scene,"wood")


def knots():
    # Matched 78.07 x 34.70 mm detail, centered on two branch junctions.
    w,h = 216*.24/664,96*.24/664
    scene = studio(1344,295,w*1344/664)
    offset = 340*w/664
    u,v = 158/240,.6
    surface(material(root/"pine_flat"),w,h,666,296,(-offset,0),
            uv_bounds=(u-w/.48,v-h/.24,u+w/.48,v+h/.24))
    surface(material(ROOT.parent/"genesis01/reference.jpg",scan=True),w,h,2,2,(offset,0),
            uv_bounds=(1796/2048,1-874/2048,2012/2048,1-778/2048))
    save(scene,"knots")


def bark(view):
    folder = root/"ponderosa_bark"
    if view == "tile":
        scene = studio(656,656,1.8,True)
        surface(material(folder),1.8,1.8,1280,1280,repeats=2)
    elif view == "detail":
        scene = studio(976,528,.315,True)
        surface(material(folder),.315,.315,734,734,uv_bounds=(.325,.325,.675,.675))
    else:
        clay = view == "clay"
        scene = studio(304 if clay else 496,656 if clay else 1200,.74 if clay else .813,True)
        obj = surface(material(folder,clay=clay),.9,.9,1024,1024,trunk=True)
        obj.rotation_euler.y = 2.17 if clay else 0
    save(scene,view)


def single_pack(folder, output):
    """Render a single pack at the dimensions recorded by its generator."""
    rec = json.loads((folder/"metadata.json").read_text())["recipe"]
    is_bark = "trunk_height_mm" in rec
    if is_bark:
        w,h = rec["trunk_circumference_mm"]*.001,rec["trunk_height_mm"]*.001
        span_x = w/math.pi*1.15
    else:
        w,h = rec["width_mm"]*.001,rec["height_mm"]*.001
        span_x = w
    width = args.res_x or (496 if is_bark else 1280)
    height = args.res_y or (1200 if is_bark else round(width*h/w))
    if min(width,height)<1 or max(width,height)>1600:
        raise ValueError("Choose image dimensions between 1 and 1600 px")
    span = max(span_x/width, h/height*(.9 if is_bark else 1))*max(width,height)
    scene = studio(width,height,span,is_bark)
    surface(material(folder),w,h,1024,1024 if is_bark else round(h/w*1024),trunk=is_bark)
    output.parent.mkdir(parents=True,exist_ok=True)
    scene.render.filepath = str(output)
    bpy.ops.render.render(write_still=True)



if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode",choices=["wood","bark","suite","tile","trunk","detail","clay"],default="suite")
    p.add_argument("--samples",type=int,default=64)
    p.add_argument("--out",type=Path,default=ROOT/"qa/raw")
    p.add_argument("--pbr-dir",type=Path,help="Single pack, requires a PNG path for --out")
    p.add_argument("--res-x",type=int)
    p.add_argument("--res-y",type=int)
    p.add_argument("--root",type=Path,default=ROOT/"out")
    args = p.parse_args(sys.argv[sys.argv.index("--")+1:])
    args.out = args.out.resolve()
    if args.pbr_dir:
        if args.out.suffix.lower() != ".png":
            p.error("Use --out file.png with --pbr-dir")
        single_pack(args.pbr_dir.resolve(),args.out)
    elif args.out.suffix.lower() == ".png":
        p.error("Suite views require an output directory")
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        root = args.root.resolve()
        if args.mode in ("wood","suite"):
            wood()
            knots()
        if args.mode != "wood":
            for view in (["trunk","detail","tile","clay"] if args.mode in ("suite","bark") else [args.mode]):
                bark(view)
