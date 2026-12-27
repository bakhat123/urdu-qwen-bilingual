"""Render report.md -> report.pdf (markdown-it + headless Chrome)."""
import re, subprocess, os
from markdown_it import MarkdownIt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
s = re.sub(r"^---\n.*?\n---\n", "", open("report.md").read(), flags=re.S)
body = MarkdownIt("commonmark").enable("table").render(s)
# isolate Urdu runs so they render right-to-left inside English sentences
body = re.sub(r"([\u0600-\u06FF][\u0600-\u06FF\s\d،۔؟,%]*[\u0600-\u06FF۔؟])", r'<bdi dir="rtl">\1</bdi>', body)
css = """@page{size:A4;margin:14mm 14mm}body{font-family:'DejaVu Serif',serif;font-size:9pt;line-height:1.28}
h1{font-size:14pt;margin:0 0 3px}h2{font-size:11pt;margin:8px 0 2px;border-bottom:1px solid #999}
table{border-collapse:collapse;font-size:7.6pt;margin:3px 0;width:100%}td,th{border:1px solid #bbb;padding:1px 3px;text-align:center}
td:first-child,th:first-child{text-align:left}img{max-width:82%;display:block;margin:3px auto}
p,li{margin:1.5px 0}ul,ol{margin:2px 0;padding-left:18px}blockquote{margin:3px 8px;color:#333;font-size:8.2pt}code{font-size:7.9pt}
img[alt="SFT curves"]{max-width:48%}img[alt="Q1 trade-off"]{max-width:70%}img[alt="Pairwise win rates"]{max-width:68%}"""
open("report.html", "w").write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>")
subprocess.run(["google-chrome", "--headless", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf=report.pdf", "report.html"],
               stderr=subprocess.DEVNULL, check=True)
print(subprocess.run(["pdfinfo", "report.pdf"], capture_output=True, text=True).stdout.split("Pages:")[1].split()[0], "pages")
