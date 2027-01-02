"""导入接口的离线测试。使用真实 LangGraph，替换外部解析、模型和数据库操作。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.http import import_server
from app.process.import_.agent.nodes import (
    node_bge_embedding, node_import_milvus, node_item_name_recognition, node_pdf_to_md,
)
from app.shared.utils.task_utils import clear_task, get_running_task_list, get_task_status


class ImportServerTest(TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(import_server.app))
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.parse = self.enterContext(patch.object(node_pdf_to_md, "parse_pdf_to_markdown"))
        self.recognize = self.enterContext(patch.object(
            node_item_name_recognition, "recognize_and_index_item_name", side_effect=lambda state: state
        ))
        self.enterContext(patch.object(
            node_bge_embedding, "generate_chunk_embeddings", side_effect=lambda state: state
        ))
        self.index = self.enterContext(patch.object(
            node_import_milvus, "index_chunks", side_effect=lambda state: state
        ))

    def upload(self, *files):
        with patch.object(import_server, "PROJECT_ROOT", self.temp):
            response = self.client.post("/upload", files=[("files", f) for f in files])
        if response.is_success:
            for task_id in response.json()["task_ids"]:
                self.addCleanup(clear_task, task_id)
        return response

    def test_html(self):
        page = self.client.get("/html")
        self.assertEqual(page.status_code, 200)
        self.assertIn("text/html", page.headers["content-type"])
        self.assertIn("知识库文件导入", page.text)
        self.assertIn("formData.append('files', file)", page.text)

    def test_pdf_and_md(self):
        content = "# 测试标题\n这是测试正文。".encode()
        progress = []

        def parse_pdf(state):
            task_id = state["task_id"]
            progress.append((get_task_status(task_id), get_running_task_list(task_id)))
            md_path = Path(state["pdf_path"]).with_suffix(".md")
            md_path.write_bytes(content)
            state["md_path"] = str(md_path)
            return state

        self.parse.side_effect = parse_pdf
        response = self.upload(("手册.pdf", b"%PDF-test", "application/pdf"),
                               ("手册.md", content, "text/markdown"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["code"], 200)
        pdf_id, md_id = response.json()["task_ids"]
        self.assertNotEqual(pdf_id, md_id)
        self.assertEqual(progress, [("processing", ["PDF转Markdown"])])
        for task_id in (pdf_id, md_id):
            status = self.client.get(f"/status/{task_id}").json()
            self.assertEqual(status["status"], "completed")
            self.assertEqual(status["running_list"], [])
            self.assertEqual(status["done_list"][-1], "导入向量库")
            self.assertEqual("PDF转Markdown" in status["done_list"], task_id == pdf_id)
            self.assertEqual(len(list(self.temp.glob(f"output/*/{task_id}/chunks.json"))), 1)
        self.assertEqual(self.index.call_count, 2)

    def test_failed_task(self):
        self.parse.side_effect = RuntimeError("模拟解析失败")
        response = self.upload(("test.pdf", b"%PDF-test", "application/pdf"))
        task_id = response.json()["task_ids"][0]
        status = self.client.get(f"/status/{task_id}").json()
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["running_list"], [])
        self.assertNotIn("PDF转Markdown", status["done_list"])
        self.recognize.assert_not_called()
        self.index.assert_not_called()

    def test_invalid_requests(self):
        for name, data in [("../test.md", b"a"), ("test.txt", b"a"), ("empty.md", b"")]:
            with self.subTest(name=name):
                response = self.upload(("valid.md", b"test"), (name, data))
                self.assertEqual(response.status_code, 400)
        self.assertFalse((self.temp / "output").exists())
        self.assertEqual(self.client.post("/upload").status_code, 422)
        self.assertEqual(self.client.get("/status/unknown").status_code, 404)
