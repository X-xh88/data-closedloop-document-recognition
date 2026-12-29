#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
label_studio_client.py -- 标注平台对接 (严格通过公开 REST API)

设计原则 (对应大作业"接口边界"要求):
  - Label Studio 作为外部服务, 本系统只通过 /api/storages, /api/projects,
    /api/tasks, /api/annotations 等公开 API 交互, 不直接读写其内部数据库;
  - 预标注通过 ML Backend 协议 (POST /predict) 挂载, 标注员只做"改错";
  - 所有导出结果经 API 拉取后落盘为版本化资产 (由 dataset_versioning 负责)。

环境变量: LABEL_STUDIO_URL (默认 http://localhost:8080), LABEL_STUDIO_TOKEN
未配置 token 时提供 --mock 模式: 用本地 JSON 模拟标注平台, 保证无平台也能演示闭环。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
URL = os.environ.get("LABEL_STUDIO_URL", "http://localhost:8080")
TOKEN = os.environ.get("LABEL_STUDIO_TOKEN", "")
HEADERS = {"Authorization": f"Token {TOKEN}"} if TOKEN else {}


class LSClient:
    """Label Studio 公开 REST API 客户端；不触碰平台内部数据库。"""
    def __init__(self, base: str = URL, token: str = TOKEN):
        self.base = base.rstrip("/")
        self.headers = {"Authorization": f"Token {token}"} if token else {}

    def _req(self, method: str, path: str, **kw):
        """统一请求入口：30s 超时、HTTP 错误直接抛出、无响应体返回 None。"""
        r = requests.request(method, self.base + path, headers=self.headers, timeout=30, **kw)
        r.raise_for_status()
        return r.json() if r.text else None

    def create_project(self, title: str, label_config: str) -> dict:
        """创建标注项目并挂载 ML_BACKEND_URL 指定的预标注后端。"""
        return self._req("POST", "/api/projects", json={
            "title": title, "label_config": label_config,
            "ml_backend_url": os.environ.get("ML_BACKEND_URL", "http://localhost:9090"),
        })

    def import_tasks(self, project_id: int, image_paths: list[Path]) -> int:
        """批量导入任务: 每条 task 的 data.image 使用本地文件服务可访问 URL。"""
        tasks = [{"data": {"image": f"http://localhost:8081/data/{p.name}", "image_id": p.stem}}
                 for p in image_paths]
        self._req("POST", f"/api/projects/{project_id}/tasks/bulk", json=tasks)
        return len(tasks)

    def export_annotations(self, project_id: int) -> list[dict]:
        """按 JSON 格式导出全部任务标注，供下游转换为版本化数据集。"""
        return self._req("GET", f"/api/projects/{project_id}/export",
                         params={"export_type": "JSON"})

    def create_prediction(self, task_id: int, result: list[dict], score: float) -> dict:
        """把预标注作为 prediction 写入任务, 标注员打开即为'已画好框, 只改错'。"""
        return self._req("POST", f"/api/tasks/{task_id}/predictions",
                         json={"result": result, "model_version": "prelabel-yolo-v0",
                               "score": score})

    def create_task_with_prediction(self, project_id: int, image_path: Path,
                                    result: list[dict]) -> dict:
        """一步: 导入单图 + 附带预标注结果 (线上异常回流时使用)。"""
        return self._req("POST", f"/api/projects/{project_id}/tasks", json={
            "data": {"image": f"http://localhost:8081/data/{image_path.name}",
                     "image_id": image_path.stem},
            "predictions": [{"result": result, "model_version": "online-model"}],
        })


class MockLSClient:
    """离线演示用: 用本地 JSON 文件模拟标注平台的任务/预测/导出行为。

    与 LSClient 共享 import_tasks / create_prediction / export_annotations 接口，
    使无标注平台环境也能演示「导入 -> 预标注 -> 导出」协议链路。
    """
    def __init__(self, root: Path):
        self.root = root
        self.db = root / "mock_ls.json"
        self.state = json.loads(self.db.read_text(encoding="utf-8")) if self.db.exists() \
            else {"tasks": [], "predictions": {}, "annotations": {}}

    def _save(self):
        """将模拟平台状态写回 results/mock_ls.json。"""
        self.db.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")

    def import_tasks(self, project_id: int, image_paths: list[Path]) -> int:
        for p in image_paths:
            self.state["tasks"].append({"id": p.stem, "image": str(p)})
        self._save()
        return len(image_paths)

    def create_prediction(self, task_id: str, result: list[dict], score: float) -> dict:
        self.state["predictions"][task_id] = result
        self._save()
        return {"task": task_id, "n": len(result)}

    def export_annotations(self, project_id: int) -> list[dict]:
        return [{"id": t["id"], "data": t,
                 "annotations": [{"result": self.state["predictions"].get(t["id"], [])}]}
                for t in self.state["tasks"]]


def demo() -> None:
    """演示: 导入冷启动 6 张图并为每张挂载预标注结果 (Mock 模式)。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--project", type=int, default=1)
    args, _ = ap.parse_known_args()
    paths = sorted((ROOT / "data" / "raw" / "images").glob("*.jpg"))[:6]
    client = MockLSClient(ROOT / "results") if args.mock else LSClient()
    n = client.import_tasks(args.project, paths)
    # 预标注结果用真实 YOLO 推理生成 (此处用占位框演示协议格式)
    for p in paths:
        result = [{"type": "rectangle", "from_name": "bbox", "to_name": "image",
                   "value": {"x": 20, "y": 20, "width": 200, "height": 40,
                             "rectanglelabels": ["shop"]}}]
        client.create_prediction(p.stem, result, 0.9)
    print(f"imported {n} tasks + prelabels; backend={'mock' if args.mock else 'real'}")


if __name__ == "__main__":
    demo()
