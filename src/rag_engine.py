import re
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False


# ==========================================
# اسناد مرجع اولیه (در صورت خالی بودن پوشه knowledge_base خودکار ساخته می‌شوند)
# ==========================================
SEED_KNOWLEDGE_DOCS: dict[str, str] = {
    "01_cement_green_concrete_standards.md": """# استانداردهای مصرف سرباره در سیمان و بتن سبز (EN 197-1 / ASTM C989 / EN 196-3)

## معیارهای شیمیایی و مدول هیدرولیکی (EN 197-1 و ASTM C989)
در استاندارد EN 197-1 برای سرباره‌های کوره بلند به‌عنوان ماده مکمل سیمانی (SCM)، نسبت جرمی (CaO + MgO) / SiO2 باید بزرگ‌تر از ۱.۰ باشد و مجموع سه اکسید CaO + MgO + SiO2 حداقل دو سوم جرم سرباره را تشکیل دهد. سرباره کوره پاتیل (LFS) به دلیل CaO و Al2O3 بالاتر و SiO2 کمتر نسبت به GGBFS، معمولاً مدول هیدرولیکی بالاتری دارد (HM = CaO / (SiO2 + Al2O3 + FeO))؛ بازه ۱.۷ تا ۲.۳ نشانه فعالیت هیدرولیکی مستقیم و بازه ۱.۳ تا ۱.۷ نشانه رفتار هیدرولیکی نهفته مناسب برای مکمل سیمانی یا فعال‌سازی قلیایی است.

## پایداری حجمی و محدودیت آهک آزاد و منیزیا (EN 196-3 و ASTM C151)
اصلی‌ترین محدودیت مصرف مستقیم سرباره کوره پاتیل در بتن، ریسک انبساط حجمی تاخیری ناشی از هیدراسیون آهک آزاد (f-CaO) و پریکلاز (MgO) است. در استاندارد EN 197-1 سقف MgO در کلینکر سیمان پرتلند ۵.۰ درصد است، اما در سرباره‌های شیشه‌ای‌شده (آمورف) درصدهای بالاتر MgO تا حدود ۸ تا ۱۰ درصد در صورت عدم حضور پریکلاز کریستالی آزاد قابل کنترل است. آزمون پایداری حجمی لوشاتلیه (EN 196-3، حد مجاز انبساط <= 10 mm) و آزمون اتوکلاو (ASTM C151، حد مجاز <= 0.80%) پیش از مصرف صنعتی در بتن الزامی است.

## اثر نرخ سرد شدن و درصد فاز آمورف
غربالگری صرفاً مبتنی بر ترکیب شیمیایی (XRF) کافی نیست؛ سردسازی سریع (گرانوله‌سازی با آب یا هوا) درصد فاز آمورف را افزایش داده، از تبلور فازهای غیرفعال جلوگیری می‌کند و فعالیت پوزولانی/هیدرولیکی سرباره را در بتن سبز به‌طور محسوسی بالا می‌برد.
""",
    "02_self_healing_concrete_hot_mixing.md": """# بتن خودترمیم‌شونده و اصلاح حرارتی/اختلاط گرم سرباره پاتیل (Hot-Mixing)

## مکانیزم خودترمیم‌شوندگی ذاتی (Autogenous Self-Healing) با LFS
سرباره کوره پاتیل حاوی فازهای هیدرولیکی و سیمانی مانند دی‌کلسیم سیلیکات (C2S)، مایِنیت (C12A7)، تری‌کلسیم آلومینات (C3A) و گلنیت است. هنگام ایجاد ریزترک در بتن (معمولاً در عرض ۱۰۰ تا ۳۰۰ میکرومتر)، نفوذ رطوبت و دی‌اکسید کربن محلول باعث هیدراسیون تاخیری ذرات واکنش‌نداده C2S و آلومینات‌های کلسیم و تشکیل ژل ثانویه C-S-H، اترینگایت و رسوب کربنات کلسیم (کلسیت) درون ترک می‌شود که نفوذپذیری آب را به‌شدت کاهش می‌دهد.

## پتانسیل ترکیبی و ریسک پودرشوندگی (تبدیل β-C2S به γ-C2S)
در نسبت وزنی CaO/SiO2 نزدیک به استوکیومتری C2S (حدود ۱.۸ تا ۲.۵) و با Al2O3 کم (< 15%)، سرد شدن آهسته سرباره در محدوده دمایی ۵۰۰ تا ۶۷۵ درجه سانتی‌گراد باعث تبدیل فازی β-C2S به γ-C2S همراه با حدود ۱۲ درصد انبساط حجمی و پودرشوندگی خودبه‌خودی (Dusting) می‌شود. اگرچه پودر شدن هزینه آسیاب را کم می‌کند، اما فاز γ-C2S در دمای محیط فعالیت هیدرولیکی ضعیفی دارد و برای بتن خودترمیم‌شونده، تثبیت فاز فعال β-C2S و حضور آلومینات‌های کلسیم (Al2O3 بین ۱۲ تا ۲۵ درصد) مطلوب‌تر است.

## نقش اختلاط گرم (Hot-Mixing / Hot-Stage Modification)
در روش اختلاط گرم، پیش از انجماد کامل سرباره پاتیل، افزودنی‌های اصلاح‌کننده (مانند منابع سیلیسی/آلومینایی یا خاکستر بادی) یا کنترل نرخ سردسازی اعمال می‌شود تا آهک آزاد در فاز سیلیکاتی/آلومیناتی تثبیت شود، از تبدیل مخرب β به γ-C2S جلوگیری گردد و سرباره خروجی مستقیماً برای تولید بتن سبز و خودترمیم‌شونده با پایداری حجمی مطمئن آماده شود.
""",
    "03_fluoride_leaching_environmental_limits.md": """# حدود زیست‌محیطی شستشوی فلوراید (CaF2) در بازیافت سرباره (EU 2003/33/EC و EPA TCLP)

## استانداردهای شستشو (EN 12457-2 و US EPA TCLP Method 1311)
حضور فلوئورین (CaF2) در سرباره کوره پاتیل مهم‌ترین ریسک زیست‌محیطی در کاربردهای عمرانی و راه‌سازی است. بر اساس مصوبه اتحادیه اروپا 2003/33/EC (آزمون شستشو EN 12457-2 با نسبت مایع به جامد L/S = 10 L/kg)، حدود مجاز یون فلوراید محلول (F-) برای پسماند خنثی (Inert Waste) برابر ۱۰ mg/kg، برای پسماند غیرخطرناک (Non-Hazardous) برابر ۱۵۰ mg/kg و برای پسماند خطرناک برابر ۵۰۰ mg/kg است.

## آستانه عملیاتی درصد CaF2 در سرباره پاتیل
- CaF2 <= 1.5 wt%: ریسک شستشوی فلوراید پایین؛ مناسب برای بررسی در بتن سبز، سیمان و زیرسازی راه‌سازی.
- 1.5 < CaF2 <= 4.0 wt%: ریسک متوسط؛ انجام آزمون شستشوی فلوراید (EN 12457 یا TCLP) و کنترل اثر تاخیراندازی فلوراید روی زمان گیرش سیمان پیش از مصرف الزامی است.
- CaF2 > 4.0 wt%: ریسک بالا؛ علاوه بر افزایش خوردگی نسوز پاتیل، احتمال تجاوز غلظت فلوراید شسته‌شده از حد پسماند خنثی بالاست و مصرف مستقیم در بتن یا پروژه‌های مجاور آب‌های زیرزمینی بدون تثبیت شیمیایی (تشکیل فاز کم‌انحلال کاسپیدین 3CaO.2SiO2.CaF2) توصیه نمی‌شود.
""",
    "04_ladle_refining_desulfurization_refractory.md": """# پنجره بهینه تصفیه در کوره پاتیل: ویسکوزیته، گوگردزدایی و حفاظت نسوز

## پنجره ویسکوزیته و نسبت CaO/Al2O3
برای تصفیه مؤثر در کوره پاتیل (LFS)، ویسکوزیته فاز مذاب سرباره باید در بازه حدود ۰.۰۵ تا ۰.۳۰ Pa.s (۰.۵ تا ۳.۰ پواز) در دمای ۱۶۰۰ درجه سانتی‌گراد حفظ شود. ویسکوزیته خیلی پایین (< 0.04 Pa.s) باعث خوردگی شدید نسوز و گیراندازی سرباره در فولاد می‌شود و ویسکوزیته بالا (> 0.35 Pa.s) سینتیک گوگردزدایی و شناورسازی آخال‌های غیرفلزی را کند می‌کند. نسبت CaO/Al2O3 در بازه ۱.۷ تا ۲.۳ (نزدیک به یوتکتیک کم‌ذوب C12A7) و شاخص مانسمان (CaO / (SiO2 * Al2O3)) در بازه ۰.۲۰ تا ۰.۳۵ پنجره بهینه جذب آخال و گوگردزدایی را فراهم می‌کند.

## ظرفیت گوگردزدایی (Sosinsky & Sommerville 1986) و اثر اکسیدهای آهن و منگنز
ظرفیت سولفیدی سرباره (log Cs) تابع قوی بازیسیته نوری (Optical Basicity) و دماست. با این حال در عمل، نسبت توزیع گوگرد (Ls) به شدت تحت تاثیر فعالیت اکسیژن مذاب (a_O) است (log Ls = log Cs - log a_O - 935/T + 1.375). افزایش مجموع FeO + MnO به بالای ۲ تا ۲.۵ درصد در سرباره پاتیل، پتانسیل اکسیژن فصل مشترک را بالا برده و راندمان گوگردزدایی و کلین‌استیل را به شدت افت می‌دهد.

## حفاظت نسوز منیزیت-کربنی (MgO-C)
برای جلوگیری از انحلال شیمیایی آجرهای MgO-C خط سرباره پاتیل، مقدار MgO سرباره باید نزدیک به حد اشباع (معمولاً ۶ تا ۱۰ درصد وزنی) نگهداری شود. MgO کمتر از ۶ درصد موجب سایش سریع نسوز و MgO بالای ۱۲ درصد باعث رسوب ذرات جامد پریکلاز و افزایش شدید ویسکوزیته مؤثر (مطابق رابطه Einstein-Roscoe) می‌شود.
""",
    "05_internal_recycling_and_road_subbase.md": """# بازیافت داخلی در فولادسازی (EAF/LF) و کاربرد در راه‌سازی

## بازگشت داخلی به چرخه فولادسازی (Internal Recycling)
سرباره‌های کوره پاتیل با CaO بالای ۴۵ درصد، Al2O3 بین ۱۲ تا ۳۰ درصد و FeO + MnO پایین (<= 2.5%) گزینه بسیار اقتصادی برای جایگزینی ۲۰ تا ۴۰ درصد آهک پخته و روان‌ساز در کوره قوس الکتریکی (EAF) یا پاتیل بعدی هستند. نکات اجرایی شامل پایش میزان گوگرد انباشته‌شده در سرباره بازگشتی (جلوگیری از برگشت گوگرد به مذاب) و بریکت‌سازی یا استفاده گرم برای جلوگیری از هدررفت گردوغبار ناشی از پودرشوندگی است.

## کاربرد در راه‌سازی، زیرسازی و تثبیت خاک (ASTM D4792)
استفاده از LFS در لایه‌های زیرساس راه‌سازی و تثبیت خاک‌های رسی به دلیل خاصیت قلیایی و سیمانی آن رایج است، اما مشروط به دو کنترل کلیدی است: اول، هوادهی (Aging) کنترل‌شده (معمولاً ۳ تا ۶ ماه یا هوادهی با بخار) تا زمانی که انبساط ناشی از هیدراسیون در آزمون ASTM D4792 به زیر ۰.۵ درصد برسد؛ دوم، تایید ایمنی شستشوی فلوراید و فلزات سنگین در صورت استفاده از CaF2.
""",
}


# ==========================================
# دیکشنری بسط دوزبانه اصطلاحات متالورژیکی (فارسی <-> انگلیسی)
# ==========================================
BILINGUAL_EXPANSION_MAP: list[tuple[list[str], str]] = [
    (["بتن", "سیمان", "مکمل سیمانی", "هیدرولیکی", "scm", "concrete", "cement"],
     "بتن سیمان مکمل سیمانی مدول هیدرولیکی concrete cement scm en 197-1 astm c989 hydraulic modulus"),
    (["خودترمیم", "ترمیم", "ترک", "self-healing", "healing", "crack"],
     "خودترمیم شونده ترک کلسیت c2s c12a7 self-healing autogenous crack calcite c-s-h"),
    (["اختلاط گرم", "اصلاح حرارتی", "سرد شدن", "آمورف", "شیشه", "hot-mixing", "quenching", "amorphous"],
     "اختلاط گرم اصلاح حرارتی سردسازی سریع فاز آمورف گرانوله hot-mixing hot-stage modification quenching amorphous"),
    (["پودرشوندگی", "پودر", "انبساط", "آهک آزاد", "dusting", "c2s", "expansion", "soundness", "f-cao"],
     "پودرشوندگی انبساط حجمی آهک آزاد لوشاتلیه اتوکلاو dusting beta-c2s gamma-c2s f-cao soundness en 196-3 astm c151"),
    (["فلوراید", "فلوئورین", "شستشو", "زیست محیطی", "caf2", "fluoride", "leaching", "tclp"],
     "فلوراید فلوئورین شستشو زیست محیطی پسماند caf2 fluoride leaching tclp en 12457 2003/33/ec cuspidine"),
    (["گوگرد", "گوگردزدایی", "سولفیدی", "desulfurization", "sulfur", "cs", "ls"],
     "گوگرد گوگردزدایی ظرفیت سولفیدی توزیع گوگرد desulfurization sulfide capacity log cs ls sosinsky sommerville"),
    (["ویسکوزیته", "سیالیت", "روان", "کسر جامد", "viscosity", "fluidity", "einstein", "roscoe"],
     "ویسکوزیته سیالیت روانساز کسر جامد viscosity fluidity mannesmann einstein-roscoe urbain riboud"),
    (["نسوز", "خوردگی", "منیزیا", "پریکلاز", "refractory", "mgo", "periclase", "wear"],
     "نسوز منیزیت کربنی سایش خوردگی پریکلاز refractory mgo-c mgo periclase saturation"),
    (["راه‌سازی", "راهسازی", "زیرسازی", "آسفالت", "تثبیت خاک", "هوادهی", "road", "subbase", "aging"],
     "راه‌سازی زیرسازی تثبیت خاک هوادهی road subbase soil stabilization aging astm d4792"),
    (["بازیافت داخلی", "قوس الکتریکی", "آهک", "eaf", "internal recycling", "briquette"],
     "بازیافت داخلی فولادسازی کوره قوس الکتریکی بریکت eaf lf internal recycling lime replacement"),
     (["کوره", "مقصد", "کنورتر", "قوس", "پاتیل", "کوره بلند", "زینتر", "آگلومراسیون", "کلینکر", "القایی", "مسیریابی", "بریکت", "bof", "eaf", "lf", "bf", "sinter", "kiln", "induction", "furnace"],
     "مسیریابی چندکوره‌ای بازگشت سرباره کوره پاتیل قوس الکتریکی کنورتر اکسیژنی BOF LD آگلومراسیون کوره بلند Sinter BF کوره دوار سیمان کلینکر کوره القایی نسوز اسیدی بریکت multi-furnace recycling router"),
]


class LightweightMetallurgyRAG:
    """
    موتور بازیابی دانش سبک (RAG) مبتنی بر Hybrid TF-IDF (کلمه‌ای + زیرکلمه‌ای)
    با پشتیبانی از فایل‌های Markdown، TXT و PDF در پوشه knowledge_base.
    """

    def __init__(self, kb_dir: Optional[Path] = None, auto_seed: bool = True):
        base_dir = Path(__file__).resolve().parent.parent
        self.kb_dir = Path(kb_dir) if kb_dir else (base_dir / "knowledge_base")
        self.kb_dir.mkdir(parents=True, exist_ok=True)

        self.chunks: list[dict] = []
        self.word_vectorizer: Optional[TfidfVectorizer] = None
        self.char_vectorizer: Optional[TfidfVectorizer] = None
        self.word_matrix = None
        self.char_matrix = None
        self.loaded_files: list[str] = []
        self.pdf_warnings: list[str] = []

        if auto_seed:
            self._ensure_seed_docs()
        self.rebuild_index()

    def _ensure_seed_docs(self) -> None:
        """در صورت خالی بودن پوشه knowledge_base، اسناد مرجع اولیه را ایجاد می‌کند."""
        existing = (
            list(self.kb_dir.glob("*.md"))
            + list(self.kb_dir.glob("*.txt"))
            + list(self.kb_dir.glob("*.pdf"))
        )
        if not existing:
            for filename, content in SEED_KNOWLEDGE_DOCS.items():
                (self.kb_dir / filename).write_text(content.strip() + "\n", encoding="utf-8")

    @staticmethod
    def _normalize_text(text: str) -> str:
        """یکسان‌سازی حروف فارسی/عربی (ی و ک) و پاک‌سازی فاصله‌های اضافه."""
        t = text.replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
        t = re.sub(r"\s+", " ", t).strip()
        return t

    def _expand_bilingual_query(self, query: str) -> str:
        """افزودن کلیدواژه‌های معادل فارسی/انگلیسی متالورژیکی به کوئری برای بازیابی دوزبانه."""
        q_norm = self._normalize_text(query).lower()
        extras = []
        for triggers, expansion in BILINGUAL_EXPANSION_MAP:
            if any(tr.lower() in q_norm for tr in triggers):
                extras.append(expansion)
        if extras:
            return f"{q_norm} {' '.join(extras)}"
        return q_norm

    @staticmethod
    def _split_markdown_or_text(text: str, source_name: str, max_chars: int = 900) -> list[dict]:
        """بخش‌بندی متن بر اساس سرتیترهای Markdown یا پاراگراف‌ها."""
        lines = text.splitlines()
        doc_title = source_name
        current_section = "بخش عمومی"
        buffer: list[str] = []
        raw_sections: list[tuple[str, str]] = []

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("# ") and doc_title == source_name:
                doc_title = stripped.lstrip("# ").strip()
            elif stripped.startswith("## "):
                if buffer:
                    raw_sections.append((current_section, "\n".join(buffer).strip()))
                    buffer = []
                current_section = stripped.lstrip("# ").strip()
            else:
                buffer.append(line)

        if buffer:
            raw_sections.append((current_section, "\n".join(buffer).strip()))

        chunks = []
        chunk_idx = 0
        for sec_title, sec_body in raw_sections:
            if not sec_body:
                continue
            if len(sec_body) <= max_chars:
                chunk_idx += 1
                chunks.append(
                    {
                        "chunk_id": f"{source_name}#{chunk_idx}",
                        "source_file": source_name,
                        "doc_title": doc_title,
                        "section": sec_title,
                        "text": sec_body,
                    }
                )
            else:
                paras = [p.strip() for p in re.split(r"\n\s*\n", sec_body) if p.strip()]
                curr = ""
                for p in paras:
                    if len(curr) + len(p) + 2 <= max_chars:
                        curr = (curr + "\n\n" + p).strip()
                    else:
                        if curr:
                            chunk_idx += 1
                            chunks.append(
                                {
                                    "chunk_id": f"{source_name}#{chunk_idx}",
                                    "source_file": source_name,
                                    "doc_title": doc_title,
                                    "section": sec_title,
                                    "text": curr,
                                }
                            )
                        curr = p[:max_chars]
                if curr:
                    chunk_idx += 1
                    chunks.append(
                        {
                            "chunk_id": f"{source_name}#{chunk_idx}",
                            "source_file": source_name,
                            "doc_title": doc_title,
                            "section": sec_title,
                            "text": curr,
                        }
                    )
        return chunks

    @staticmethod
    def _extract_pdf_chunks(pdf_path: Path, max_chars: int = 950) -> list[dict]:
        """استخراج و قطعه‌بندی متن از فایل PDF با ثبت شماره صفحه."""
        reader = PdfReader(str(pdf_path))
        chunks = []
        chunk_idx = 0
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if len(page_text) < 40:
                continue
            start = 0
            while start < len(page_text):
                end = min(len(page_text), start + max_chars)
                snippet = page_text[start:end].strip()
                if len(snippet) >= 40:
                    chunk_idx += 1
                    chunks.append(
                        {
                            "chunk_id": f"{pdf_path.name}#p{page_num}_{chunk_idx}",
                            "source_file": pdf_path.name,
                            "doc_title": pdf_path.stem.replace("_", " "),
                            "section": f"صفحه {page_num}",
                            "text": snippet,
                        }
                    )
                if end >= len(page_text):
                    break
                start = max(start + 1, end - 120)
        return chunks

    def rebuild_index(self) -> dict:
        """خواندن مجدد تمام فایل‌های knowledge_base و ساخت ایندکس Hybrid TF-IDF."""
        self.chunks = []
        self.loaded_files = []
        self.pdf_warnings = []

        files = sorted(
            list(self.kb_dir.glob("*.md"))
            + list(self.kb_dir.glob("*.txt"))
            + list(self.kb_dir.glob("*.pdf"))
        )

        for fpath in files:
            suffix = fpath.suffix.lower()
            try:
                if suffix in (".md", ".txt"):
                    raw_text = fpath.read_text(encoding="utf-8", errors="ignore")
                    f_chunks = self._split_markdown_or_text(raw_text, fpath.name)
                    if f_chunks:
                        self.chunks.extend(f_chunks)
                        self.loaded_files.append(fpath.name)
                elif suffix == ".pdf":
                    if not HAS_PYPDF:
                        self.pdf_warnings.append(
                            f"کتابخانه pypdf نصب نیست؛ فایل {fpath.name} خوانده نشد."
                        )
                        continue
                    f_chunks = self._extract_pdf_chunks(fpath)
                    if f_chunks:
                        self.chunks.extend(f_chunks)
                        self.loaded_files.append(fpath.name)
            except Exception as exc:
                self.pdf_warnings.append(f"خطا در خواندن {fpath.name}: {exc}")

        if not self.chunks:
            self.word_vectorizer = None
            self.char_vectorizer = None
            self.word_matrix = None
            self.char_matrix = None
            return self.get_stats()

        corpus = [
            self._normalize_text(f"{c['doc_title']} {c['section']} {c['text']}").lower()
            for c in self.chunks
        ]

        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=True,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )

        self.word_matrix = self.word_vectorizer.fit_transform(corpus)
        self.char_matrix = self.char_vectorizer.fit_transform(corpus)
        return self.get_stats()

    def get_stats(self) -> dict:
        return {
            "kb_dir": str(self.kb_dir),
            "n_documents": len(self.loaded_files),
            "n_chunks": len(self.chunks),
            "files": list(self.loaded_files),
            "pypdf_available": HAS_PYPDF,
            "warnings": list(self.pdf_warnings),
        }

    def retrieve(
        self, query: str, top_k: int = 4, min_score: float = 0.05
    ) -> list[dict]:
        """بازیابی مرتبط‌ترین قطعات دانش همراه با امتیاز شباهت و مشخصات منبع."""
        if not self.chunks or self.word_vectorizer is None or self.char_vectorizer is None:
            return []

        expanded_q = self._expand_bilingual_query(query)
        if not expanded_q.strip():
            return []

        q_word = self.word_vectorizer.transform([expanded_q])
        q_char = self.char_vectorizer.transform([expanded_q])

        sim_word = cosine_similarity(q_word, self.word_matrix).ravel()
        sim_char = cosine_similarity(q_char, self.char_matrix).ravel()
        combined = 0.65 * sim_word + 0.35 * sim_char

        top_indices = np.argsort(combined)[::-1][: max(1, int(top_k))]
        results = []
        for idx in top_indices:
            score = float(combined[idx])
            if score < min_score:
                continue
            item = dict(self.chunks[idx])
            item["score"] = round(score, 4)
            results.append(item)
        return results

    @staticmethod
    def format_context_for_prompt(retrieved_chunks: list[dict]) -> str:
        """قالب‌بندی قطعات بازیابی‌شده برای تزریق به پرامپت ایجنت با قید ارجاع دقیق به منبع."""
        if not retrieved_chunks:
            return "هیچ سند مرتبطی از پایگاه دانش برای این پرسش بازیابی نشد."

        blocks = []
        for i, ch in enumerate(retrieved_chunks, start=1):
            blocks.append(
                f"[منبع {i}: {ch['source_file']} | بخش: {ch['section']} | امتیاز شباهت: {ch['score']}]\n"
                f"{ch['text']}"
            )
        return "\n\n".join(blocks)


if __name__ == "__main__":
    rag = LightweightMetallurgyRAG()
    print("RAG STATS:", rag.get_stats())
    for test_q in [
        "حد مجاز شستشوی فلوراید و CaF2 در بتن سبز چیست؟",
        "مکانیزم بتن خودترمیم‌شونده و ریسک پودرشوندگی C2S چطور است؟",
    ]:
        print("\nQUERY:", test_q)
        hits = rag.retrieve(test_q, top_k=2)
        for h in hits:
            print(f"  -> {h['source_file']} | {h['section']} (score={h['score']})")