"""Zero-Dependency Industry-Standard OpenUSD (.usda) & MaterialX 1.38 (.mtlx) PBR Exporter.

Exports any Simulature PBR material directory (both standalone wood/bark/inverse packs:
`basecolor.png`, `normalGL.png`, `roughness.png`, `ao.png`, `height16.png`, `metallic.png`,
and packed 2K surface triplets: `<stem>_albedo.png`, `<stem>_normal.png`, `<stem>_mr.png`)
into spec-compliant MaterialX 1.38 XML (`.mtlx`) and OpenUSD ASCII (`.usda`) files ready for
direct import into Unreal Engine 5, Blender, Houdini Solaris, NVIDIA Omniverse, and Isaac Sim.
"""
from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET


def _sanitize_id(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not clean or clean[0].isdigit():
        clean = "Mat_" + clean
    return clean


def _discover_pack_maps(pack_dir: Path, stem: str | None = None) -> dict[str, str]:
    """Locate PBR texture filenames inside `pack_dir` (returns relative POSIX filenames)."""
    pack_dir = Path(pack_dir)
    maps: dict[str, str] = {}

    if stem is not None:
        cand = {
            "basecolor": f"{stem}_albedo.png",
            "normal": f"{stem}_normal.png",
            "orm": f"{stem}_mr.png",
            "height": f"{stem}_height16.png",
        }
        for k, fn in cand.items():
            if (pack_dir / fn).is_file():
                maps[k] = fn
        if maps:
            return maps

    # Standard Simulature wood / bark / inverse directory layout
    std = {
        "basecolor": "basecolor.png",
        "normal": "normalGL.png",
        "roughness": "roughness.png",
        "ao": "ao.png",
        "metallic": "metallic.png",
        "height": "height16.png",
        "macro_disp": "macro_disp16.png",
    }
    for k, fn in std.items():
        if (pack_dir / fn).is_file():
            maps[k] = fn
    if maps:
        return maps

    # Auto-detect first `<stem>_albedo.png` triplet in directory
    albs = sorted(pack_dir.glob("*_albedo.png"))
    if albs:
        auto_stem = albs[0].name[: -len("_albedo.png")]
        return _discover_pack_maps(pack_dir, stem=auto_stem)

    raise FileNotFoundError(f"No Simulature PBR maps found in {pack_dir} (stem={stem!r})")


def export_materialx(
    pack_dir: Path,
    out_mtlx: Path | None = None,
    *,
    material_name: str | None = None,
    stem: str | None = None,
    uv_scale: float = 1.0,
    displacement_m: float = 0.015,
    ior: float = 1.5,
    transmission: float = 0.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.08,
    sheen: float = 0.0,
    anisotropy: float = 0.0,
) -> Path:
    """Write a spec-compliant MaterialX 1.38 `.mtlx` file referencing all discovered PBR textures."""
    pack_dir = Path(pack_dir)
    maps = _discover_pack_maps(pack_dir, stem=stem)
    mat_id = _sanitize_id(material_name or stem or pack_dir.name)
    out_path = Path(out_mtlx) if out_mtlx is not None else (pack_dir / f"{mat_id}.mtlx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute relative texture paths from out_path.parent
    def _rel(fn: str) -> str:
        try:
            return (pack_dir / fn).resolve().relative_to(out_path.parent.resolve()).as_posix()
        except ValueError:
            return (pack_dir / fn).resolve().as_posix()

    root = ET.Element("materialx", {"version": "1.38", "colorspace": "lin_rec709"})
    ng_name = f"NG_{mat_id}"
    ng = ET.SubElement(root, "nodegraph", {"name": ng_name})

    # Shared tiled texcoord
    tc = ET.SubElement(ng, "texcoord", {"name": "UV0", "type": "vector2"})
    ET.SubElement(tc, "input", {"name": "index", "type": "integer", "value": "0"})
    uv_mul = ET.SubElement(ng, "multiply", {"name": "UV_Tile", "type": "vector2"})
    ET.SubElement(uv_mul, "input", {"name": "in1", "type": "vector2", "nodename": "UV0"})
    ET.SubElement(uv_mul, "input", {"name": "in2", "type": "float", "value": f"{uv_scale:.4f}"})

    outputs: dict[str, tuple[str, str]] = {}

    if "basecolor" in maps:
        im = ET.SubElement(ng, "image", {"name": "Tex_BaseColor", "type": "color3", "colorspace": "srgb_texture"})
        ET.SubElement(im, "input", {"name": "file", "type": "filename", "value": _rel(maps["basecolor"])})
        ET.SubElement(im, "input", {"name": "texcoord", "type": "vector2", "nodename": "UV_Tile"})
        out_n = ET.SubElement(ng, "output", {"name": "out_basecolor", "type": "color3", "nodename": "Tex_BaseColor"})
        outputs["base_color"] = ("color3", out_n.attrib["name"])

    if "orm" in maps:
        im_orm = ET.SubElement(ng, "image", {"name": "Tex_ORM", "type": "vector3"})
        ET.SubElement(im_orm, "input", {"name": "file", "type": "filename", "value": _rel(maps["orm"])})
        ET.SubElement(im_orm, "input", {"name": "texcoord", "type": "vector2", "nodename": "UV_Tile"})
        ext_r = ET.SubElement(ng, "extract", {"name": "Extract_Roughness", "type": "float"})
        ET.SubElement(ext_r, "input", {"name": "in", "type": "vector3", "nodename": "Tex_ORM"})
        ET.SubElement(ext_r, "input", {"name": "index", "type": "integer", "value": "1"})
        ET.SubElement(ng, "output", {"name": "out_roughness", "type": "float", "nodename": "Extract_Roughness"})
        outputs["specular_roughness"] = ("float", "out_roughness")

        ext_m = ET.SubElement(ng, "extract", {"name": "Extract_Metallic", "type": "float"})
        ET.SubElement(ext_m, "input", {"name": "in", "type": "vector3", "nodename": "Tex_ORM"})
        ET.SubElement(ext_m, "input", {"name": "index", "type": "integer", "value": "2"})
        ET.SubElement(ng, "output", {"name": "out_metallic", "type": "float", "nodename": "Extract_Metallic"})
        outputs["metalness"] = ("float", "out_metallic")
    else:
        if "roughness" in maps:
            im_r = ET.SubElement(ng, "image", {"name": "Tex_Roughness", "type": "float"})
            ET.SubElement(im_r, "input", {"name": "file", "type": "filename", "value": _rel(maps["roughness"])})
            ET.SubElement(im_r, "input", {"name": "texcoord", "type": "vector2", "nodename": "UV_Tile"})
            ET.SubElement(ng, "output", {"name": "out_roughness", "type": "float", "nodename": "Tex_Roughness"})
            outputs["specular_roughness"] = ("float", "out_roughness")
        if "metallic" in maps:
            im_m = ET.SubElement(ng, "image", {"name": "Tex_Metallic", "type": "float"})
            ET.SubElement(im_m, "input", {"name": "file", "type": "filename", "value": _rel(maps["metallic"])})
            ET.SubElement(im_m, "input", {"name": "texcoord", "type": "vector2", "nodename": "UV_Tile"})
            ET.SubElement(ng, "output", {"name": "out_metallic", "type": "float", "nodename": "Tex_Metallic"})
            outputs["metalness"] = ("float", "out_metallic")

    if "normal" in maps:
        im_n = ET.SubElement(ng, "image", {"name": "Tex_NormalGL", "type": "vector3"})
        ET.SubElement(im_n, "input", {"name": "file", "type": "filename", "value": _rel(maps["normal"])})
        ET.SubElement(im_n, "input", {"name": "texcoord", "type": "vector2", "nodename": "UV_Tile"})
        nm = ET.SubElement(ng, "normalmap", {"name": "NormalMap_GL", "type": "vector3"})
        ET.SubElement(nm, "input", {"name": "in", "type": "vector3", "nodename": "Tex_NormalGL"})
        ET.SubElement(nm, "input", {"name": "scale", "type": "float", "value": "1.0"})
        ET.SubElement(ng, "output", {"name": "out_normal", "type": "vector3", "nodename": "NormalMap_GL"})
        outputs["normal"] = ("vector3", "out_normal")

    disp_key = "macro_disp" if "macro_disp" in maps else ("height" if "height" in maps else None)
    if disp_key is not None:
        im_h = ET.SubElement(ng, "image", {"name": "Tex_Height16", "type": "float"})
        ET.SubElement(im_h, "input", {"name": "file", "type": "filename", "value": _rel(maps[disp_key])})
        ET.SubElement(im_h, "input", {"name": "texcoord", "type": "vector2", "nodename": "UV_Tile"})
        ET.SubElement(ng, "output", {"name": "out_height", "type": "float", "nodename": "Tex_Height16"})

    # Autodesk StandardSurface shader + material binding
    sh_name = f"SR_{mat_id}"
    sh = ET.SubElement(root, "standard_surface", {"name": sh_name, "type": "surfaceshader"})
    ET.SubElement(sh, "input", {"name": "base", "type": "float", "value": "1.0"})
    ET.SubElement(sh, "input", {"name": "specular", "type": "float", "value": "1.0"})
    ET.SubElement(sh, "input", {"name": "specular_IOR", "type": "float", "value": f"{ior:.4f}"})
    if transmission > 0.0:
        ET.SubElement(sh, "input", {"name": "transmission", "type": "float", "value": f"{transmission:.4f}"})
    if clearcoat > 0.0:
        ET.SubElement(sh, "input", {"name": "coat", "type": "float", "value": f"{clearcoat:.4f}"})
        ET.SubElement(sh, "input", {"name": "coat_roughness", "type": "float", "value": f"{clearcoat_roughness:.4f}"})
    if sheen > 0.0:
        ET.SubElement(sh, "input", {"name": "sheen", "type": "float", "value": f"{sheen:.4f}"})
    if anisotropy > 0.0:
        ET.SubElement(sh, "input", {"name": "specular_anisotropy", "type": "float", "value": f"{anisotropy:.4f}"})
    for in_name, (in_type, out_name) in outputs.items():
        ET.SubElement(sh, "input", {"name": in_name, "type": in_type, "nodegraph": ng_name, "output": out_name})

    disp_name = None
    if disp_key is not None:
        disp_name = f"DP_{mat_id}"
        dp = ET.SubElement(root, "displacement", {"name": disp_name, "type": "displacementshader"})
        ET.SubElement(dp, "input", {"name": "displacement", "type": "float", "nodegraph": ng_name, "output": "out_height"})
        ET.SubElement(dp, "input", {"name": "scale", "type": "float", "value": f"{displacement_m:.5f}"})

    sm = ET.SubElement(root, "surfacematerial", {"name": mat_id, "type": "material"})
    ET.SubElement(sm, "input", {"name": "surfaceshader", "type": "surfaceshader", "nodename": sh_name})
    if disp_name is not None:
        ET.SubElement(sm, "input", {"name": "displacementshader", "type": "displacementshader", "nodename": disp_name})

    ET.indent(root, space="  ")
    xml_text = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
    out_path.write_text(xml_text, encoding="utf-8")
    return out_path


def export_openusd(
    pack_dir: Path,
    out_usda: Path | None = None,
    *,
    material_name: str | None = None,
    stem: str | None = None,
    uv_scale: float = 1.0,
    with_preview_mesh: bool = True,
    ior: float = 1.5,
    transmission: float = 0.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.08,
) -> Path:
    """Write a spec-compliant OpenUSD ASCII `.usda` material (UsdPreviewSurface + optional preview quad)."""
    pack_dir = Path(pack_dir)
    maps = _discover_pack_maps(pack_dir, stem=stem)
    mat_id = _sanitize_id(material_name or stem or pack_dir.name)
    out_path = Path(out_usda) if out_usda is not None else (pack_dir / f"{mat_id}.usda")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _rel(fn: str) -> str:
        try:
            return "./" + (pack_dir / fn).resolve().relative_to(out_path.parent.resolve()).as_posix()
        except ValueError:
            return (pack_dir / fn).resolve().as_posix()

    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{mat_id}_Root"',
        "    metersPerUnit = 1",
        '    upAxis = "Y"',
        '    doc = "Simulature First-Principles Physically Simulated PBR Material (UsdPreviewSurface)"',
        ")",
        "",
        f'def Xform "{mat_id}_Root"',
        "{",
        f'    def Material "{mat_id}"',
        "    {",
        f'        token outputs:surface.connect = </{mat_id}_Root/{mat_id}/PBRShader.outputs:surface>',
        "",
        '        def Shader "STReader"',
        "        {",
        '            uniform token info:id = "UsdPrimvarReader_float2"',
        '            token inputs:varname = "st"',
        "            float2 outputs:result",
        "        }",
        "",
        '        def Shader "UVTransform"',
        "        {",
        '            uniform token info:id = "UsdTransform2d"',
        f'            float2 inputs:in.connect = </{mat_id}_Root/{mat_id}/STReader.outputs:result>',
        f"            float2 inputs:scale = ({uv_scale:.4f}, {uv_scale:.4f})",
        "            float2 outputs:result",
        "        }",
    ]

    pbr_inputs: list[str] = [
        '            uniform token info:id = "UsdPreviewSurface"',
        "            int inputs:useSpecularWorkflow = 0",
        f"            float inputs:ior = {ior:.4f}",
    ]
    if clearcoat > 0.0:
        pbr_inputs.append(f"            float inputs:clearcoat = {clearcoat:.4f}")
        pbr_inputs.append(f"            float inputs:clearcoatRoughness = {clearcoat_roughness:.4f}")
    if transmission > 0.0:
        pbr_inputs.append(f"            float inputs:opacity = {max(0.05, 1.0 - transmission):.4f}")

    def _add_tex(node: str, rel_file: str, color_space: str, scale: str | None = None, bias: str | None = None) -> None:
        lines.extend([
            "",
            f'        def Shader "{node}"',
            "        {",
            '            uniform token info:id = "UsdUVTexture"',
            f"            asset inputs:file = @{rel_file}@",
            f'            token inputs:sourceColorSpace = "{color_space}"',
            f'            float2 inputs:st.connect = </{mat_id}_Root/{mat_id}/UVTransform.outputs:result>',
            '            token inputs:wrapS = "repeat"',
            '            token inputs:wrapT = "repeat"',
        ])
        if scale is not None:
            lines.append(f"            float4 inputs:scale = {scale}")
        if bias is not None:
            lines.append(f"            float4 inputs:bias = {bias}")
        lines.extend([
            "            float3 outputs:rgb",
            "            float outputs:r",
            "            float outputs:g",
            "            float outputs:b",
            "        }",
        ])

    if "basecolor" in maps:
        _add_tex("TexBaseColor", _rel(maps["basecolor"]), "sRGB")
        pbr_inputs.append(f'            color3f inputs:diffuseColor.connect = </{mat_id}_Root/{mat_id}/TexBaseColor.outputs:rgb>')

    if "normal" in maps:
        _add_tex("TexNormalGL", _rel(maps["normal"]), "raw", scale="(2, 2, 2, 1)", bias="(-1, -1, -1, 0)")
        pbr_inputs.append(f'            normal3f inputs:normal.connect = </{mat_id}_Root/{mat_id}/TexNormalGL.outputs:rgb>')

    if "orm" in maps:
        _add_tex("TexORM", _rel(maps["orm"]), "raw")
        pbr_inputs.append(f'            float inputs:occlusion.connect = </{mat_id}_Root/{mat_id}/TexORM.outputs:r>')
        pbr_inputs.append(f'            float inputs:roughness.connect = </{mat_id}_Root/{mat_id}/TexORM.outputs:g>')
        pbr_inputs.append(f'            float inputs:metallic.connect = </{mat_id}_Root/{mat_id}/TexORM.outputs:b>')
    else:
        if "ao" in maps:
            _add_tex("TexAO", _rel(maps["ao"]), "raw")
            pbr_inputs.append(f'            float inputs:occlusion.connect = </{mat_id}_Root/{mat_id}/TexAO.outputs:r>')
        if "roughness" in maps:
            _add_tex("TexRoughness", _rel(maps["roughness"]), "raw")
            pbr_inputs.append(f'            float inputs:roughness.connect = </{mat_id}_Root/{mat_id}/TexRoughness.outputs:r>')
        if "metallic" in maps:
            _add_tex("TexMetallic", _rel(maps["metallic"]), "raw")
            pbr_inputs.append(f'            float inputs:metallic.connect = </{mat_id}_Root/{mat_id}/TexMetallic.outputs:r>')
        else:
            pbr_inputs.append("            float inputs:metallic = 0.0")

    lines.extend(["", '        def Shader "PBRShader"', "        {", *pbr_inputs, "            token outputs:surface", "        }", "    }"])

    if with_preview_mesh:
        lines.extend([
            "",
            '    def Mesh "PreviewTile" (',
            '        prepend apiSchemas = ["MaterialBindingAPI"]',
            "    )",
            "    {",
            "        int[] faceVertexCounts = [4]",
            "        int[] faceVertexIndices = [0, 1, 2, 3]",
            f'        rel material:binding = </{mat_id}_Root/{mat_id}>',
            "        normal3f[] normals = [(0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0)]",
            "        point3f[] points = [(-0.5, 0, 0.5), (0.5, 0, 0.5), (0.5, 0, -0.5), (-0.5, 0, -0.5)]",
            '        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (interpolation = "vertex")',
            "    }",
        ])

    lines.append("}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_pbr_interop(
    pack_dir: Path,
    out_dir: Path | None = None,
    *,
    fmt: str = "all",          # all | usd | mtlx
    material_name: str | None = None,
    stem: str | None = None,
    uv_scale: float = 1.0,
    ior: float = 1.5,
    transmission: float = 0.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.08,
    sheen: float = 0.0,
    anisotropy: float = 0.0,
) -> dict[str, Path]:
    """Export any Simulature PBR pack to OpenUSD (.usda) and/or MaterialX (.mtlx)."""
    pack_dir = Path(pack_dir)
    dest = Path(out_dir) if out_dir is not None else pack_dir
    dest.mkdir(parents=True, exist_ok=True)
    mat_id = _sanitize_id(material_name or stem or pack_dir.name)
    written: dict[str, Path] = {}
    if fmt in ("all", "mtlx"):
        written["mtlx"] = export_materialx(
            pack_dir, dest / f"{mat_id}.mtlx", material_name=mat_id, stem=stem, uv_scale=uv_scale,
            ior=ior, transmission=transmission, clearcoat=clearcoat,
            clearcoat_roughness=clearcoat_roughness, sheen=sheen, anisotropy=anisotropy,
        )
    if fmt in ("all", "usd"):
        written["usda"] = export_openusd(
            pack_dir, dest / f"{mat_id}.usda", material_name=mat_id, stem=stem, uv_scale=uv_scale,
            ior=ior, transmission=transmission, clearcoat=clearcoat, clearcoat_roughness=clearcoat_roughness,
        )
    return written
