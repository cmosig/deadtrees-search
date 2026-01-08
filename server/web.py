#!/usr/bin/env python
from __future__ import annotations

import argparse
import base64
import io
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

from deadtrees_search.config import load_config
from deadtrees_search.searcher import load_resources, search_with_resources


def render_html(query: str, results, models: list[str], selected_model: str):
    body = []
    body.append("<html><head><title>Orthophoto Search</title></head><body>")
    body.append("<h1>Orthophoto Search</h1>")
    body.append(
        "<form method='GET' action='/'>"
        "<input type='text' name='q' size='60' value='{q}' autofocus>"
        "<select name='model'>"
    )
    for mid in models:
        sel = " selected" if mid == selected_model else ""
        body.append(f"<option value='{mid}'{sel}>{mid}</option>")
    body.append(
        "</select><input type='submit' value='Search'></form>".format(
            q=query.replace("'", "&apos;") if query else ""
        )
    )

    if query:
        body.append(f"<p>Query: <b>{query}</b></p>")
    if results:
        body.append("<h2>Top results</h2>")
        for rank, (oid, info) in enumerate(results, start=1):
            body.append(
                "<div style='border:1px solid #ccc; padding:8px; margin-bottom:12px;'>"
                f"<div><b>{rank}. {oid}</b> (best score={info['best_score']:.4f})</div>"
                "<div style='display:flex; gap:8px; overflow-x:auto;'>"
            )
            for prow in info["rows"]:
                img_b64 = prow.get("_preview_b64", "")
                body.append(
                    "<div style='border:1px solid #eee; padding:4px; min-width:220px;'>"
                    f"<div>patch={prow['patch_id']}</div>"
                    f"<div>score={prow.get('_score', 0):.4f}</div>"
                    f"<div>bbox=({prow['x0']},{prow['y0']})-({prow['x1']},{prow['y1']})</div>"
                )
                if img_b64:
                    body.append(
                        f"<div><img src='data:image/png;base64,{img_b64}' "
                        "style='max-width:200px; height:auto;'/></div>"
                    )
                body.append("</div>")
            body.append("</div></div>")

    body.append("</body></html>")
    return "\n".join(body).encode("utf-8")


def load_patch_image(row: dict, preview_size: int = 256) -> str:
    """
    Load the patch window as a base64 PNG string.
    """
    x0, y0, x1, y1 = [int(row[k]) for k in ("x0", "y0", "x1", "y1")]
    path = Path(row["file_path"])
    if not path.exists():
        return ""
    try:
        with rasterio.open(path) as src:
            bands = [1, 2, 3] if src.count >= 3 else [1]
            w = x1 - x0
            h = y1 - y0
            scale = max(w, h) / max(preview_size, 1)
            factor = max(1, int(math.ceil(scale)))
            out_w = max(1, w // factor)
            out_h = max(1, h // factor)

            window = Window(x0, y0, w, h)
            data = src.read(
                indexes=bands,
                window=window,
                out_shape=(len(bands), out_h, out_w),
                resampling=Resampling.bilinear,
                masked=True,
            )
            arr = np.where(data.mask, 0, data.data)
            arr = np.moveaxis(arr, 0, -1)
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


class SearchHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        query = params.get("q", [""])[0].strip()
        model_id = params.get("model", [self.server.default_model])[0]
        if model_id not in self.server.model_ids:
            model_id = self.server.default_model

        results = []
        if query:
            bundle, index, metadata = self.server.get_resources(model_id)
            results = search_with_resources(
                query=query,
                top_k=self.server.top_k,
                bundle=bundle,
                index=index,
                metadata=metadata,
                per_orthophoto_max=self.server.per_ortho_max,
            )
            # attach previews for each patch row
            for _, info in results:
                for prow in info["rows"]:
                    prow["_preview_b64"] = load_patch_image(
                        prow, preview_size=self.server.preview_size
                    )

        html = render_html(query, results, self.server.model_ids, model_id)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def log_message(self, fmt, *args):
        # quieter logging
        return


def run_server(cfg_path: str, device_id: int, host: str, port: int):
    cfg = load_config(cfg_path)
    model_ids = [m.get("id") for m in (cfg.get("models") or []) if m.get("id")]
    if not model_ids:
        raise ValueError("No models defined in config.")
    default_model = model_ids[0]
    top_k = int(cfg["search"]["top_k"])
    per_ortho_max = int(cfg["search"].get("per_orthophoto_max", top_k))
    preview_size = int(cfg["search"].get("preview_size", 256))

    server = HTTPServer((host, port), SearchHandler)
    server.model_ids = model_ids
    server.default_model = default_model
    server.top_k = top_k
    server.per_ortho_max = per_ortho_max
    server.preview_size = preview_size
    server.cfg = cfg
    server.device_id = device_id
    server.resource_cache = {}

    def get_resources(model_id: str):
        if model_id in server.resource_cache:
            return server.resource_cache[model_id]
        bundle, index, metadata = load_resources(
            cfg, device_id=device_id, model_id=model_id
        )
        server.resource_cache[model_id] = (bundle, index, metadata)
        return bundle, index, metadata

    server.get_resources = get_resources

    print(f"[server] Listening on http://{host}:{port}")
    print("[server] Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] Shutting down.")
        server.server_close()


def parse_args():
    ap = argparse.ArgumentParser(
        description="Minimal web server for orthophoto search."
    )
    ap.add_argument("--config", type=str, default="configs/prototype.yaml")
    ap.add_argument("--device-id", type=int, default=0, help="CUDA device id")
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    return ap.parse_args()


def main():
    args = parse_args()
    run_server(args.config, args.device_id, args.host, args.port)


if __name__ == "__main__":
    main()
