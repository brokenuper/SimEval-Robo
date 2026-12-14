#!/usr/bin/env python3
"""纯标准库断点续传 OCI 镜像下载器（用于弱网下稳定拉取大镜像并通过 docker load 导入）。

按 HTTP Range 分片拉取 manifest、config 与所有 layer blob，断连自动刷新 Bearer Token
并从已写入字节无缝续传，全部通过 SHA-256 校验后写出 Docker 29 兼容的 OCI 布局目录。
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


ACCEPT_MANIFESTS = ", ".join(
    [
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
    ]
)

READ_BUF_BYTES = 256 * 1024  # 单次流式落盘缓冲大小（256 KiB）


def _sha256_file(path):
    """分块计算文件 SHA-256 摘要，避免大文件占满内存。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _parse_www_authenticate(header):
    """解析 WWW-Authenticate 响应头中的 realm / service / scope 参数。"""
    params = {}
    for key, val in re.findall(r'(\w+)="([^"]*)"', header):
        params[key.lower()] = val
    return params


def _parse_content_range(header):
    """解析 HTTP 206 响应的 Content-Range 头，返回 (start, end, total)。"""
    if not header:
        return None
    m = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", header.strip())
    if not m:
        return None
    start = int(m.group(1))
    end = int(m.group(2))
    total = int(m.group(3)) if m.group(3).isdigit() else -1
    return start, end, total


class ResumableOCIFetcher:
    """支持匿名 Bearer 鉴权刷新与字节级断点续传的镜像拉取客户端。"""

    def __init__(self, registry, repo, proxy=None):
        self.registry = registry.rstrip("/")
        self.repo = repo.strip("/")
        proxy_map = {"http": proxy, "https": proxy} if proxy else {}
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxy_map))
        self._token = None

    def _fetch_token(self, www_auth):
        params = _parse_www_authenticate(www_auth)
        realm = params.get("realm")
        if not realm:
            raise RuntimeError(f"无法解析 WWW-Authenticate 头: {www_auth}")
        query_items = []
        if "service" in params:
            query_items.append(("service", params["service"]))
        if "scope" in params:
            query_items.append(("scope", params["scope"]))
        sep = "&" if "?" in realm else "?"
        token_url = realm + (sep + urllib.parse.urlencode(query_items) if query_items else "")
        req = urllib.request.Request(token_url, headers={"User-Agent": "simeval-oci-fetcher/1.0"})
        with self.opener.open(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        token = payload.get("token") or payload.get("access_token")
        if not token:
            raise RuntimeError(f"鉴权响应中缺少 token 字段: {realm}")
        return token

    def _open_with_auth(self, url, headers=None, timeout=30.0):
        """发送带可选 Bearer Token 的请求，遇 401 时自动刷新 Token 重试一次。"""
        req_headers = {"User-Agent": "simeval-oci-fetcher/1.0"}
        if headers:
            req_headers.update(headers)
        if self._token:
            req_headers["Authorization"] = f"Bearer {self._token}"

        req = urllib.request.Request(url, headers=req_headers)
        try:
            return self.opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                www_auth = exc.headers.get("WWW-Authenticate", "")
                if www_auth:
                    self._token = self._fetch_token(www_auth)
                    req_headers["Authorization"] = f"Bearer {self._token}"
                    req2 = urllib.request.Request(url, headers=req_headers)
                    return self.opener.open(req2, timeout=timeout)
            raise

    def fetch_manifest(self, tag):
        """获取 linux/amd64 平台的原始 manifest 字节、mediaType 与解析字典。"""
        url = f"https://{self.registry}/v2/{self.repo}/manifests/{tag}"
        with self._open_with_auth(url, headers={"Accept": ACCEPT_MANIFESTS}, timeout=30.0) as resp:
            raw = resp.read()
            media_type = resp.headers.get("Content-Type", "").split(";")[0].strip()
        data = json.loads(raw.decode("utf-8"))

        # 若返回多架构索引表，筛选 linux/amd64 对应的具体 manifest
        if "manifests" in data:
            selected = None
            for sub in data["manifests"]:
                plat = sub.get("platform") or {}
                if plat.get("os") == "linux" and plat.get("architecture") == "amd64":
                    selected = sub
                    break
            if selected is None:
                raise RuntimeError("镜像索引中未找到 linux/amd64 平台 manifest。")
            sub_digest = selected["digest"]
            sub_media = selected.get("mediaType") or ACCEPT_MANIFESTS
            sub_url = f"https://{self.registry}/v2/{self.repo}/manifests/{sub_digest}"
            with self._open_with_auth(sub_url, headers={"Accept": sub_media}, timeout=30.0) as resp:
                raw = resp.read()
                media_type = resp.headers.get("Content-Type", "").split(";")[0].strip() or sub_media
            actual_hex = hashlib.sha256(raw).hexdigest()
            expected_hex = sub_digest.split(":", 1)[1]
            if actual_hex != expected_hex:
                raise RuntimeError(f"Manifest 摘要不匹配: 期望 {expected_hex}, 实际 {actual_hex}")
            data = json.loads(raw.decode("utf-8"))

        if not media_type:
            media_type = data.get("mediaType") or "application/vnd.docker.distribution.manifest.v2+json"
        return raw, media_type, data

    def download_blob(self, digest, expected_size, blobs_dir, chunk_bytes):
        """分片断点续传单个 blob，并在落盘完成后校验整文件 SHA-256。"""
        algo, hex_digest = digest.split(":", 1)
        if algo != "sha256":
            raise ValueError(f"不支持的摘要算法: {digest}")

        final_path = os.path.join(blobs_dir, hex_digest)
        part_path = os.path.join(blobs_dir, f"{hex_digest}.part")
        short_id = hex_digest[:12]

        if os.path.exists(final_path) and os.path.getsize(final_path) == expected_size:
            if _sha256_file(final_path) == hex_digest:
                print(
                    f"[SKIP] {short_id} ({expected_size / (1024**2):.2f} MiB 已校验)",
                    flush=True,
                )
                return
            print(f"[WARN] {short_id} 本地文件摘要异常，重新下载", flush=True)
            os.remove(final_path)

        blob_url = f"https://{self.registry}/v2/{self.repo}/blobs/{digest}"

        for sha_attempt in range(1, 3):
            err_count = 0
            session_start_time = time.monotonic()
            session_bytes = 0
            last_report_bytes = 0
            last_fsync_bytes = 0

            while True:
                current = os.path.getsize(part_path) if os.path.exists(part_path) else 0
                if current > expected_size:
                    print(f"[WARN] {short_id} 临时文件超出预期大小，重置重下", flush=True)
                    os.remove(part_path)
                    current = 0
                if current == expected_size:
                    break

                req_end = min(current + chunk_bytes - 1, expected_size - 1)
                headers = {"Range": f"bytes={current}-{req_end}"}
                wrote_this_attempt = 0

                try:
                    with self._open_with_auth(blob_url, headers=headers, timeout=30.0) as resp:
                        status = resp.status
                        if status == 206:
                            cr = _parse_content_range(resp.headers.get("Content-Range"))
                            if cr is None or cr[0] != current:
                                raise RuntimeError(
                                    f"Content-Range 起始偏移不匹配: {resp.headers.get('Content-Range')} (期望 {current})"
                                )
                            open_mode = "ab"
                        elif status == 200:
                            if current != 0:
                                raise RuntimeError(f"期望 206 分段响应但收到 200 (start={current})")
                            open_mode = "wb"
                        else:
                            raise RuntimeError(f"异常 HTTP 状态码: {status}")

                        with open(part_path, open_mode) as out_f:
                            while True:
                                buf = resp.read(READ_BUF_BYTES)
                                if not buf:
                                    break
                                remaining = expected_size - (current + wrote_this_attempt)
                                if remaining <= 0:
                                    break
                                if len(buf) > remaining:
                                    buf = buf[:remaining]
                                out_f.write(buf)
                                wrote_this_attempt += len(buf)
                                session_bytes += len(buf)
                                total_done = current + wrote_this_attempt

                                # 每下载 64 MiB 强制刷盘并打印一次进度与 ETA
                                if total_done - last_fsync_bytes >= 64 * 1024 * 1024:
                                    out_f.flush()
                                    os.fsync(out_f.fileno())
                                    last_fsync_bytes = total_done

                                if total_done - last_report_bytes >= 64 * 1024 * 1024:
                                    elapsed = max(time.monotonic() - session_start_time, 1e-3)
                                    speed_mibs = (session_bytes / (1024**2)) / elapsed
                                    rem_mib = (expected_size - total_done) / (1024**2)
                                    eta_s = int(rem_mib / max(speed_mibs, 1e-4))
                                    pct = (total_done / max(expected_size, 1)) * 100.0
                                    print(
                                        f"[{short_id}] {total_done / (1024**2):.1f}/{expected_size / (1024**2):.1f} MiB "
                                        f"({pct:.1f}%) | {speed_mibs:.2f} MiB/s | ETA {eta_s // 60}m{eta_s % 60:02d}s",
                                        flush=True,
                                    )
                                    last_report_bytes = total_done
                            out_f.flush()

                    if wrote_this_attempt > 0:
                        err_count = 0
                    else:
                        raise RuntimeError("分段请求返回 0 字节")

                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403):
                        self._token = None
                    if wrote_this_attempt > 0:
                        err_count = 0
                    err_count += 1
                    backoff = min(60, 2 ** min(err_count, 6))
                    print(
                        f"[RETRY] {short_id} HTTP {exc.code} at {(current + wrote_this_attempt)/(1024**2):.1f} MiB "
                        f"(sleep {backoff}s)",
                        flush=True,
                    )
                    time.sleep(backoff)
                except (
                    urllib.error.URLError,
                    ssl.SSLError,
                    http.client.HTTPException,
                    TimeoutError,
                    OSError,
                    RuntimeError,
                ) as exc:
                    if wrote_this_attempt > 0:
                        err_count = 0
                    err_count += 1
                    backoff = min(60, 2 ** min(err_count, 6))
                    print(
                        f"[RETRY] {short_id} {type(exc).__name__}: {exc} at "
                        f"{(current + wrote_this_attempt)/(1024**2):.1f} MiB (sleep {backoff}s)",
                        flush=True,
                    )
                    time.sleep(backoff)

            # 整文件 SHA-256 校验，通过后原子重命名为正式 blob
            print(f"[VERIFY] {short_id} 正在校验 sha256...", flush=True)
            actual = _sha256_file(part_path)
            if actual == hex_digest:
                os.replace(part_path, final_path)
                elapsed = max(time.monotonic() - session_start_time, 1e-3)
                speed_mibs = (session_bytes / (1024**2)) / elapsed
                print(
                    f"[DONE] {short_id} ({expected_size / (1024**2):.2f} MiB, avg {speed_mibs:.2f} MiB/s)",
                    flush=True,
                )
                return
            print(
                f"[ERROR] {short_id} sha256 校验失败 ({sha_attempt}/2): 期望 {hex_digest}, 实际 {actual}",
                flush=True,
            )
            os.remove(part_path)

        raise RuntimeError(f"Blob {digest} 连续 2 次 SHA-256 校验失败。")


def main():
    parser = argparse.ArgumentParser(description="断点续传拉取 OCI 镜像并写出 docker load 布局目录。")
    parser.add_argument("--registry", default="nvcr.io", help="镜像仓库域名")
    parser.add_argument("--repo", default="nvidia/isaac-sim", help="仓库路径")
    parser.add_argument("--tag", default="4.5.0", help="镜像标签")
    parser.add_argument("--out", required=True, help="OCI 布局输出目录（建议放在仓库外）")
    parser.add_argument("--proxy", default=None, help="可选 HTTP/HTTPS 代理地址")
    parser.add_argument("--chunk-mib", type=int, default=32, help="单次 Range 分片大小（MiB）")
    parser.add_argument("--image-name", default=None, help="导入 Docker 后的目标镜像名:标签")
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out))
    blobs_dir = os.path.join(out_dir, "blobs", "sha256")
    os.makedirs(blobs_dir, exist_ok=True)

    image_name = args.image_name or f"nvcr.io/{args.repo}:{args.tag}"
    chunk_bytes = max(1, args.chunk_mib) * 1024 * 1024

    print(
        f"[START] registry={args.registry} repo={args.repo}:{args.tag} image={image_name} "
        f"proxy={args.proxy or 'DIRECT'} chunk={args.chunk_mib}MiB out={out_dir}",
        flush=True,
    )

    fetcher = ResumableOCIFetcher(args.registry, args.repo, proxy=args.proxy)
    manifest_bytes, manifest_media_type, manifest_json = fetcher.fetch_manifest(args.tag)
    manifest_hex = hashlib.sha256(manifest_bytes).hexdigest()
    with open(os.path.join(blobs_dir, manifest_hex), "wb") as f:
        f.write(manifest_bytes)

    config_desc = manifest_json["config"]
    layer_descs = manifest_json["layers"]

    # 对重复的空层摘要去重，避免重复下载
    seen = set()
    unique_descs = []
    for desc in [config_desc] + layer_descs:
        dg = desc["digest"]
        if dg not in seen:
            seen.add(dg)
            unique_descs.append(desc)

    total_gib = sum(d["size"] for d in unique_descs) / (1024**3)
    print(
        f"[MANIFEST] {manifest_hex[:12]} | unique_blobs={len(unique_descs)} | total={total_gib:.2f} GiB",
        flush=True,
    )

    for idx, desc in enumerate(unique_descs, start=1):
        print(
            f"[BLOB {idx}/{len(unique_descs)}] {desc['digest'][:19]}... ({desc['size'] / (1024**2):.2f} MiB)",
            flush=True,
        )
        fetcher.download_blob(
            digest=desc["digest"],
            expected_size=desc["size"],
            blobs_dir=blobs_dir,
            chunk_bytes=chunk_bytes,
        )

    # 写出 Docker 29 / containerd 兼容的 oci-layout、index.json 与 manifest.json
    with open(os.path.join(out_dir, "oci-layout"), "w", encoding="utf-8") as f:
        json.dump({"imageLayoutVersion": "1.0.0"}, f)

    index_obj = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "mediaType": manifest_media_type,
                "digest": f"sha256:{manifest_hex}",
                "size": len(manifest_bytes),
                "annotations": {
                    "io.containerd.image.name": image_name,
                    "org.opencontainers.image.ref.name": args.tag,
                },
            }
        ],
    }
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index_obj, f, indent=2)

    cfg_hex = config_desc["digest"].split(":", 1)[1]
    manifest_legacy = [
        {
            "Config": f"blobs/sha256/{cfg_hex}",
            "RepoTags": [image_name],
            "Layers": [f"blobs/sha256/{d['digest'].split(':', 1)[1]}" for d in layer_descs],
        }
    ]
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest_legacy, f, indent=2)

    print(f"DOWNLOAD_COMPLETE {out_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
