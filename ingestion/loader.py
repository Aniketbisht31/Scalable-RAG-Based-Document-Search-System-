import fitz
from typing import List, Dict

class DocumentLoader:
    @staticmethod
    def load_pdf(file_path: str) -> str:
        text = ""
        try:
            with fitz.open(file_path) as doc:
                for page in doc:
                    text += page.get_text()
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
        return text

    @staticmethod
    def load_text(file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
