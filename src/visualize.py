from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import quote

from src.io_utils import link_from, load_json

NODE_COLORS = {
    "image": "#2563eb",
    "object": "#16a34a",
}

EDGE_COLORS = {
    "CONTAINS": "#64748b",
    "SIMILAR_TO": "#dc2626",
    "CO_OCCURS": "#f59e0b",
}


def _to_web_path(path: str) -> str:
    # Encode spaces/unicode so browser image URLs are reliable.
    return quote(path, safe="/:._-")


def _preview_name(relative_path: str) -> str:
    digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:20]
    return f"{digest}.jpg"


def _build_preview_image(src_path: Path, dst_path: Path, size: int = 160) -> None:
    from PIL import Image

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and dst_path.stat().st_mtime >= src_path.stat().st_mtime:
        return

    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), (11, 16, 32))
        x = (size - rgb.width) // 2
        y = (size - rgb.height) // 2
        canvas.paste(rgb, (x, y))
        canvas.save(dst_path, format="JPEG", quality=85, optimize=True)


def _prepare_preview_map(
    graph_nodes: list[dict[str, Any]], out_html: Path, input_dir: Path | None = None
) -> dict[str, str]:
    preview_map: dict[str, str] = {}
    if input_dir is None:
        input_dir = out_html.parent.parent / "input_images"
    preview_dir = out_html.parent / "previews"

    for node in graph_nodes:
        if node.get("type") != "image":
            continue

        image_id = node.get("id")
        relative_path = node.get("relative_path")
        if not image_id or not relative_path:
            continue

        src_path = input_dir / relative_path
        if not src_path.exists():
            continue

        preview_file = _preview_name(relative_path)
        dst_path = preview_dir / preview_file

        try:
            _build_preview_image(src_path, dst_path)
            preview_map[image_id] = _to_web_path(f"previews/{preview_file}")
        except Exception:
            # Fall back to source image if thumbnail generation fails.
            preview_map[image_id] = _to_web_path(link_from(out_html.parent, src_path))

    return preview_map


def _image_tooltip(node: dict[str, Any], preview_src: str | None = None) -> str:
    filename = node.get("filename") or node.get("label") or node["id"]
    thumbnail = node.get("thumbnail_path")
    objects = node.get("contains_objects", [])
    objects_text = ", ".join(objects[:20]) if objects else "None"

    lines = [f"<b>{filename}</b>"]
    if preview_src:
        lines.append(f"<br><img src='{preview_src}' width='220' loading='lazy' />")
    elif thumbnail:
        lines.append(
            f"<br><img src='{_to_web_path(str(thumbnail))}' width='220' loading='lazy' />"
        )
    lines.append(f"<br><b>Objects:</b> {objects_text}")
    return "".join(lines)


def render_pyvis(
    graph_json_path: Path,
    out_html: Path,
    highlight_image_ids: list[str] | None = None,
    input_dir: Path | None = None,
) -> None:
    try:
        from pyvis.network import Network
    except ImportError as exc:  # pragma: no cover - environment/setup path
        raise RuntimeError("pyvis is not installed. Install requirements.txt first.") from exc

    graph_data = load_json(graph_json_path, {"nodes": [], "links": []})
    highlight_set = set(highlight_image_ids or [])
    preview_map = _prepare_preview_map(graph_data.get("nodes", []), out_html, input_dir)

    net = Network(
        height="900px",
        width="100%",
        bgcolor="#0b1020",
        font_color="#f8fafc",
        directed=False,
    )
    net.barnes_hut(gravity=-22000, central_gravity=0.28, spring_length=130, damping=0.85)

    for node in graph_data.get("nodes", []):
        node_id = node["id"]
        node_type = node.get("type", "object")
        label = node.get("label", node_id)

        color = NODE_COLORS.get(node_type, "#94a3b8")
        size = 26 if node_type == "image" else 12
        border_width = 1

        if node_type == "image" and node_id in highlight_set:
            color = "#f97316"
            size = 34
            border_width = 3

        if node_type == "image":
            title = _image_tooltip(node, preview_map.get(node_id))
            image_src = preview_map.get(node_id) or _to_web_path(
                str(node.get("thumbnail_path", ""))
            )
            node_kwargs = {
                "shape": "circularImage",
                "image": image_src,
                "brokenImage": _to_web_path(str(node.get("thumbnail_path", ""))),
            }
        else:
            title = f"<b>{label}</b>"
            node_kwargs = {}

        net.add_node(
            node_id,
            label=label,
            title=title,
            color=color,
            size=size,
            borderWidth=border_width,
            **node_kwargs,
        )

    for edge in graph_data.get("links", []):
        edge_type = edge.get("type", "")
        weight = float(edge.get("weight", 0.0))
        color = EDGE_COLORS.get(edge_type, "#94a3b8")

        if edge_type == "CO_OCCURS":
            width = min(10.0, 1.0 + (weight / 2.0))
        elif edge_type == "SIMILAR_TO":
            width = max(1.0, weight * 4.0)
        else:
            width = max(1.0, weight * 2.5)

        net.add_edge(
            edge["source"],
            edge["target"],
            color=color,
            width=width,
            title=f"{edge_type} (weight={weight:.3f})",
        )

    net.set_options(
        """
        {
          "physics": {
            "enabled": true,
            "barnesHut": {
              "gravitationalConstant": -22000,
              "springLength": 130,
              "springConstant": 0.04,
              "damping": 0.85
            },
            "stabilization": {
              "enabled": true,
              "iterations": 500
            }
          },
          "interaction": {
            "hover": true,
            "tooltipDelay": 120
          },
          "nodes": {
            "font": {
              "size": 11,
              "face": "Verdana"
            }
          }
        }
        """
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(out_html))
