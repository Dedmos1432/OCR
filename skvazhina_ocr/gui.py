

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from . import pipeline

_DONE = "__DONE__"
_ERR = "__ERR__"


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.q: queue.Queue = queue.Queue()
        self.paths: dict[str, str] = {}
        self.out_dir = ""

        root.title("Распознавание буровых журналов")
        root.geometry("780x640")
        root.minsize(700, 580)
        pad = {"padx": 8, "pady": 4}

        frm = ttk.Frame(root)
        frm.pack(fill="both", expand=True, padx=10, pady=10)
        frm.columnconfigure(1, weight=1)
        r = 0

        ttk.Label(frm, text="Движок распознавания:").grid(row=r, column=0, sticky="w", **pad)
        self.engine_var = tk.StringVar(value=pipeline.ENGINES[0][0])
        self.cmb = ttk.Combobox(frm, textvariable=self.engine_var, state="readonly",
                                values=[lbl for lbl, _ in pipeline.ENGINES])
        self.cmb.grid(row=r, column=1, sticky="we", **pad)
        self.cmb.bind("<<ComboboxSelected>>", self._on_change)
        r += 1

        self.model_lbl = ttk.Label(frm, text="Модель (необязательно):")
        self.model_lbl.grid(row=r, column=0, sticky="w", **pad)
        self.model_var = tk.StringVar()
        self.model_entry = ttk.Entry(frm, textvariable=self.model_var)
        self.model_entry.grid(row=r, column=1, sticky="we", **pad)
        r += 1

        ttk.Label(frm, text="Ключ API:").grid(row=r, column=0, sticky="w", **pad)
        keyfrm = ttk.Frame(frm)
        keyfrm.grid(row=r, column=1, sticky="we", **pad)
        keyfrm.columnconfigure(0, weight=1)
        self.key_var = tk.StringVar()
        self.key_entry = ttk.Entry(keyfrm, textvariable=self.key_var, show="•")
        self.key_entry.grid(row=0, column=0, sticky="we")
        self.show_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(keyfrm, text="показать", variable=self.show_var,
                        command=self._toggle_key).grid(row=0, column=1, padx=6)
        r += 1

        self.folder_lbl = ttk.Label(frm, text="Каталог (folder id):")
        self.folder_lbl.grid(row=r, column=0, sticky="w", **pad)
        self.folder_var = tk.StringVar()
        self.folder_entry = ttk.Entry(frm, textvariable=self.folder_var)
        self.folder_entry.grid(row=r, column=1, sticky="we", **pad)
        r += 1

        self.hint = ttk.Label(frm, text="", foreground="#666", wraplength=520, justify="left")
        self.hint.grid(row=r, column=1, sticky="w", padx=8)
        r += 1

        ttk.Label(frm, text="Файл (PDF/картинка):").grid(row=r, column=0, sticky="w", **pad)
        filefrm = ttk.Frame(frm)
        filefrm.grid(row=r, column=1, sticky="we", **pad)
        filefrm.columnconfigure(0, weight=1)
        self.input_var = tk.StringVar()
        ttk.Entry(filefrm, textvariable=self.input_var).grid(row=0, column=0, sticky="we")
        ttk.Button(filefrm, text="Выбрать…", command=self._choose_input).grid(row=0, column=1, padx=6)
        r += 1

        ttk.Label(frm, text="Папка результата:").grid(row=r, column=0, sticky="w", **pad)
        outfrm = ttk.Frame(frm)
        outfrm.grid(row=r, column=1, sticky="we", **pad)
        outfrm.columnconfigure(0, weight=1)
        self.outdir_var = tk.StringVar()
        ttk.Entry(outfrm, textvariable=self.outdir_var).grid(row=0, column=0, sticky="we")
        ttk.Button(outfrm, text="Выбрать…", command=self._choose_out).grid(row=0, column=1, padx=6)
        r += 1

        self.split_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(frm, text="Журнал: резать разворот на левый/правый лист (рекомендуется)",
                        variable=self.split_var).grid(row=r, column=1, sticky="w", padx=8)
        r += 1

        btnfrm = ttk.Frame(frm)
        btnfrm.grid(row=r, column=0, columnspan=2, sticky="we", pady=8)
        self.run_btn = ttk.Button(btnfrm, text="Распознать", command=self._start)
        self.run_btn.pack(side="left", padx=8)
        self.open_btn = ttk.Button(btnfrm, text="Открыть папку с результатом",
                                   command=self._open_folder, state="disabled")
        self.open_btn.pack(side="left", padx=8)
        self.status = ttk.Label(btnfrm, text="Готов к работе.")
        self.status.pack(side="left", padx=12)
        r += 1

        frm.rowconfigure(r, weight=1)
        self.log = scrolledtext.ScrolledText(frm, height=12, state="disabled", wrap="word")
        self.log.grid(row=r, column=0, columnspan=2, sticky="nsew", padx=8, pady=6)

        self._on_change()
        self.root.after(120, self._poll)

    def _engine(self) -> str:
        label = self.engine_var.get()
        for lbl, key in pipeline.ENGINES:
            if lbl == label:
                return key
        return "gemini"

    def _on_change(self, *_):
        eng = self._engine()
        info = pipeline.ENGINE_INFO.get(eng, {})
        self.hint.config(text=info.get("key_hint", ""))
        # модель
        self.model_var.set(info.get("model_default", ""))
        if eng == "yandex":
            self.model_entry.config(state="disabled")
        else:
            self.model_entry.config(state="normal")
        # каталог (folder id) — только для Yandex
        if info.get("needs_folder"):
            self.folder_entry.config(state="normal")
            self.folder_lbl.config(foreground="")
        else:
            self.folder_var.set("")
            self.folder_entry.config(state="disabled")
            self.folder_lbl.config(foreground="#aaa")
        # подставить ключ/каталог из окружения, если есть
        self.key_var.set("")
        for env in info.get("key_env", []):
            if os.getenv(env):
                self.key_var.set(os.getenv(env)); break
        for env in info.get("folder_env", []):
            if os.getenv(env):
                self.folder_var.set(os.getenv(env)); break

    def _toggle_key(self):
        self.key_entry.config(show="" if self.show_var.get() else "•")

    def _choose_input(self):
        f = filedialog.askopenfilename(
            title="Выберите PDF или изображение",
            filetypes=[("PDF и изображения", "*.pdf *.PDF *.png *.jpg *.jpeg *.tif *.tiff"),
                       ("Все файлы", "*.*")])
        if f:
            self.input_var.set(f)
            if not self.outdir_var.get():
                self.outdir_var.set(str(Path(f).parent))

    def _choose_out(self):
        d = filedialog.askdirectory(title="Куда сохранить результат")
        if d:
            self.outdir_var.set(d)

    def _log_msg(self, msg: str):
        self.log.config(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                if isinstance(item, tuple) and item and item[0] == _DONE:
                    self.paths = item[1]
                    self.status.config(text="Готово ✔")
                    self.run_btn.config(state="normal")
                    self.open_btn.config(state="normal")
                    self._log_msg("— Готово. Файлы сохранены. —")
                elif isinstance(item, tuple) and item and item[0] == _ERR:
                    self.status.config(text="Ошибка")
                    self.run_btn.config(state="normal")
                    self._log_msg("[!] " + item[1])
                    messagebox.showerror("Ошибка", item[1])
                else:
                    self._log_msg(str(item))
        except queue.Empty:
            pass
        self.root.after(120, self._poll)

    def _start(self):
        inp = self.input_var.get().strip()
        if not inp or not Path(inp).exists():
            messagebox.showwarning("Нет файла", "Выберите существующий PDF или картинку.")
            return
        key = self.key_var.get().strip()
        if not key:
            messagebox.showwarning("Нет ключа", "Введите ключ API для выбранной модели.")
            return
        eng = self._engine()
        folder = self.folder_var.get().strip()
        if eng == "yandex" and not folder:
            messagebox.showwarning("Нет каталога",
                                   "Для Yandex Vision OCR нужен folder id (каталог Yandex Cloud).")
            return
        outdir = self.outdir_var.get().strip() or str(Path(inp).parent)
        self.out_dir = outdir
        out_base = str(Path(outdir) / (Path(inp).stem + "_распознано"))

        self.run_btn.config(state="disabled")
        self.open_btn.config(state="disabled")
        self.status.config(text="Работаю…")
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")

        params = dict(input_path=inp, out_base=out_base, engine=eng,
                      model=(self.model_var.get().strip() or None), api_key=key,
                      folder_id=(folder or None), split=self.split_var.get())
        threading.Thread(target=self._job, kwargs=params, daemon=True).start()

    def _job(self, **params):
        try:
            paths = pipeline.process_file(
                params["input_path"], params["out_base"], engine=params["engine"],
                model=params["model"], api_key=params["api_key"],
                folder_id=params["folder_id"], split=params["split"],
                log=lambda m: self.q.put(m))
            self.q.put((_DONE, paths))
        except Exception as e:  # noqa: BLE001
            self.q.put((_ERR, f"{type(e).__name__}: {e}"))

    def _open_folder(self):
        path = self.out_dir or "."
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.run(["open", path], check=False)
            else:
                subprocess.run(["xdg-open", path], check=False)
        except Exception as e:  # noqa: BLE001
            messagebox.showinfo("Папка", f"Результат здесь:\n{path}\n\n({e})")


def main() -> None:
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
