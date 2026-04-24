"""基于 Tkinter 的 C/S 客户端：选择垃圾图片并调用服务端识别。"""

from __future__ import annotations

import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import requests

SERVER_URL = os.getenv("GARBAGE_SERVER_URL", "http://127.0.0.1:8000/predict")


class ClientApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("YOLOv8 垃圾识别客户端")
        self.root.geometry("760x500")

        self.image_path_var = tk.StringVar()
        self.server_url_var = tk.StringVar(value=SERVER_URL)

        self._build_ui()

    def _build_ui(self) -> None:
        frame = ttk.Frame(self.root, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="服务端地址: ").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(frame, textvariable=self.server_url_var, width=72).grid(row=0, column=1, columnspan=2, sticky=tk.EW)

        ttk.Label(frame, text="图片路径: ").grid(row=1, column=0, sticky=tk.W, pady=(10, 0))
        ttk.Entry(frame, textvariable=self.image_path_var, width=60).grid(row=1, column=1, sticky=tk.EW, pady=(10, 0))
        ttk.Button(frame, text="选择图片", command=self.pick_image).grid(row=1, column=2, padx=(8, 0), pady=(10, 0))

        ttk.Button(frame, text="开始识别", command=self.predict).grid(row=2, column=1, sticky=tk.E, pady=12)

        self.result_text = tk.Text(frame, height=24, wrap=tk.WORD)
        self.result_text.grid(row=3, column=0, columnspan=3, sticky=tk.NSEW)

        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(3, weight=1)

    def pick_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="选择垃圾图片",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if file_path:
            self.image_path_var.set(file_path)

    def predict(self) -> None:
        image_path = self.image_path_var.get().strip()
        server_url = self.server_url_var.get().strip()

        if not image_path:
            messagebox.showwarning("提示", "请先选择图片。")
            return
        if not os.path.exists(image_path):
            messagebox.showerror("错误", f"图片不存在: {image_path}")
            return
        if not server_url:
            messagebox.showwarning("提示", "请输入服务端地址。")
            return

        try:
            with open(image_path, "rb") as f:
                files = {"file": (os.path.basename(image_path), f, "image/jpeg")}
                response = requests.post(server_url, files=files, timeout=30)

            response.raise_for_status()
            payload = response.json()
            self._show_result(payload)
        except requests.RequestException as exc:
            messagebox.showerror("网络错误", f"请求失败: {exc}")
        except json.JSONDecodeError:
            messagebox.showerror("解析错误", "服务端返回了非 JSON 数据。")

    def _show_result(self, payload: dict) -> None:
        pretty = json.dumps(payload, ensure_ascii=False, indent=2)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, pretty)


if __name__ == "__main__":
    root = tk.Tk()
    app = ClientApp(root)
    root.mainloop()
