import json
import os
import time
from pathlib import Path
from typing import Optional

try:
    from src.metallurgy_tools import LadleSlagMetallurgyEngine
    from src.rag_engine import LightweightMetallurgyRAG
except ImportError:
    from metallurgy_tools import LadleSlagMetallurgyEngine
    from rag_engine import LightweightMetallurgyRAG


def _load_dotenv_if_present() -> None:
    """
    خواندن خودکار متغیرها از فایل .env در ریشه پروژه با پشتیبانی از UTF-8 BOM.
    مقدار داخل .env در اولویت قرار می‌گیرد تا متغیرهای قدیمی ویندوز تداخل ایجاد نکنند.
    """
    base_dir = Path(__file__).resolve().parent.parent
    env_path = base_dir / ".env"
    if not env_path.exists():
        return

    try:
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val:
                os.environ[key] = val
    except Exception:
        pass


# در صورت تمایل می‌توانی کلید را مستقیم اینجا بگذاری (یا خالی بگذاری تا از .env خوانده شود)
API_KEY = ""
DEFAULT_MODEL = "gemini-3.8-flash"


class LadleSlagDecisionAgent:
    """
    ایجنت تصمیم‌یار هوشمند متالورژیکی برای مدیریت، اصلاح ترکیب و بازیافت سرباره کوره پاتیل (LFS).
    مجهز به مدل زبانی Gemini Flash با تلاش مجدد خودکار (Retry)، حالت خبره آفلاین،
    پایگاه دانش مستند (Lightweight Hybrid TF-IDF RAG)، ارزیاب چندکوره‌ای و دو ابزار محاسباتی:
    1. evaluate_slag: ارزیابی ترمودینامیکی، پیش‌بینی ویسکوزیته (ML + Conformal CI)، ΔS، بتن سبز، چندکوره‌ای و OOD
    2. run_additive_advisor: تحلیل حساسیت موازنه جرم افزودنی‌ها (+5 kg / 100 kg slag)
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, api_key: Optional[str] = None):
        _load_dotenv_if_present()
        self.engine = LadleSlagMetallurgyEngine()
        self.rag = LightweightMetallurgyRAG(auto_seed=True)
        self.model_name = model_name
        self.api_key = (api_key or API_KEY or os.getenv("GEMINI_API_KEY") or "").strip()
        self._client = None
        self.init_warning: Optional[str] = None

        self._init_llm_client()

    def _init_llm_client(self) -> None:
        self._client = None
        self.init_warning = None

    def reload_knowledge_base(self) -> dict:
        """بازسازی ایندکس پایگاه دانش پس از افزودن یا حذف فایل‌های PDF/MD/TXT."""
        return self.rag.rebuild_index()

    def get_status(self) -> dict:
        """گزارش وضعیت اتصال ایجنت، مدل یادگیری ماشین و پایگاه دانش RAG برای نمایش در داشبورد."""
        rag_stats = self.rag.get_stats()
        return {
            "llm_ready": self._client is not None,
            "llm_model": self.model_name,
            "ml_model": self.engine.metadata.get("best_model_name", "Gradient Boosting"),
            "ml_test_r2": self.engine.metadata.get("test_metrics", {}).get("Test_R2"),
            "rag_docs": rag_stats["n_documents"],
            "rag_chunks": rag_stats["n_chunks"],
            "rag_files": rag_stats["files"],
            "warning": self.init_warning,
        }

    def run_evaluation_tool(
        self,
        CaO: float,
        Al2O3: float,
        SiO2: float,
        CaF2: float = 0.0,
        MgO: float = 0.0,
        FeO: float = 0.0,
        MnO: float = 0.0,
        temperature: float = 1600.0,
        **kwargs,
    ) -> dict:
        """ابزار ۱: ارزیابی جامع ترکیب سرباره."""
        return self.engine.evaluate_slag(
            CaO=CaO,
            Al2O3=Al2O3,
            SiO2=SiO2,
            CaF2=CaF2,
            MgO=MgO,
            FeO=FeO,
            MnO=MnO,
            temperature=temperature,
            **kwargs,
        )

    def run_additive_advisor(
        self,
        base_comp: dict[str, float],
        temperature: float,
        dose_kg_per_100kg: float = 5.0,
    ) -> list[dict]:
        """
        ابزار ۲: تحلیل حساسیت موازنه جرم برای مقایسه اثر افزودن ۵ کیلوگرم از هر اکسید
        به ازای ۱۰۰ کیلوگرم سرباره پایه روی ویسکوزیته، گوگردزدایی و شاخص مانسمان.
        """
        base_eval = self.engine.evaluate_slag(
            CaO=base_comp.get("CaO", 0.0),
            Al2O3=base_comp.get("Al2O3", 0.0),
            SiO2=base_comp.get("SiO2", 0.0),
            CaF2=base_comp.get("CaF2", 0.0),
            MgO=base_comp.get("MgO", 0.0),
            FeO=base_comp.get("FeO", 0.0),
            MnO=base_comp.get("MnO", 0.0),
            temperature=temperature,
        )
        base_vis = base_eval["predicted_viscosity_Pas"]
        base_cs = base_eval["estimated_log_Cs"]

        advisor_rows = []
        for ox in ["CaO", "Al2O3", "CaF2", "MgO", "SiO2"]:
            sim = self.engine.simulate_additive(
                base_comp=base_comp,
                temperature=temperature,
                additive_oxide=ox,
                max_kg_per_100kg=dose_kg_per_100kg,
                steps=2,
            )
            after = sim[-1]
            delta_vis_pct = round(
                ((after["Viscosity_Pas"] - base_vis) / max(base_vis, 1e-6)) * 100.0, 1
            )
            delta_cs = round(after["log_Cs"] - base_cs, 3)

            advisor_rows.append(
                {
                    "additive": f"+{dose_kg_per_100kg} kg {ox} / 100kg",
                    "oxide": ox,
                    "new_wt_pct": after[f"{ox}_wt%"],
                    "new_viscosity_Pas": after["Viscosity_Pas"],
                    "delta_viscosity_pct": delta_vis_pct,
                    "new_log_Cs": after["log_Cs"],
                    "delta_log_Cs": delta_cs,
                    "new_mannesmann": after["Mannesmann_Index"],
                    "in_domain": after["In_Domain"],
                }
            )

        return advisor_rows

    def _build_contextual_rag_query(self, prompt: str, eval_data: dict) -> str:
        """تقویت کوئری بازیابی با هشدارهای متالورژیکی خودکار و اولویت‌دهی به کلیدواژه‌های چندکوره‌ای."""
        q_lower = (prompt or "").lower()
        is_furnace_q = any(
            k in q_lower
            for k in [
                "کوره", "بازگشت", "بریکت", "eaf", "lf", "bof", "کنورتر",
                "کوره بلند", "زینتر", "کلینکر", "القایی", "مقصد", "داخلی"
            ]
        )
        if is_furnace_q:
            return (
                f"{prompt} مسیریابی چندکوره‌ای بازگشت سرباره کوره پاتیل LF کوره قوس الکتریکی EAF "
                "کنورتر اکسیژنی BOF زینتر کوره بلند Sinter BF کوره دوار سیمان کلینکر کوره القایی بریکت"
            ).strip()

        extra_terms = []
        wp = eval_data.get("weight_percent", {})
        gc = eval_data.get("green_concrete_screening", {})

        if wp.get("CaF2", 0.0) > 3.5 or gc.get("fluoride_leaching_risk") == "بالا":
            extra_terms.append("فلوراید CaF2 شستشو TCLP EN 12457")
        if "بالا" in str(eval_data.get("dusting_risk_level", "")):
            extra_terms.append("پودرشوندگی C2S آهک آزاد انبساط حجمی")
        if wp.get("MgO", 8.0) < 6.0 or wp.get("MgO", 8.0) > 12.0:
            extra_terms.append("نسوز MgO-C پریکلاز")
        if eval_data.get("FeO_plus_MnO", 0.0) > 2.5:
            extra_terms.append("گوگردزدایی FeO MnO فعالیت اکسیژن")

        return f"{prompt} {' '.join(extra_terms)}".strip()
    
    def _targeted_local_insights(
        self, query: str, eval_data: dict, additive_summary: list[dict]
    ) -> list[str]:
        """تولید تحلیل تخصصی و عددی متناسب با سؤال کاربر در حالت آفلاین."""
        q = (query or "").lower()
        insights = []

        if any(
            k in q
            for k in [
                "افزودنی", "اصلاح", "ویسکوزیته", "روان", "سیال", "گوگرد",
                "caf2", "cao", "al2o3", "فلوئورین", "دما", "cs", "additive", "viscosity", "sulfur"
            ]
        ):
            in_dom = [r for r in additive_summary if r["in_domain"]] or additive_summary
            best_fluid = min(in_dom, key=lambda r: r["new_viscosity_Pas"])
            best_desulf = max(in_dom, key=lambda r: r["new_log_Cs"])

            insights.append(
                f"نتیجه شبیه‌سازی افزودنی‌ها (+۵ کیلوگرم در ۱۰۰ کیلوگرم سرباره): "
                f"بیشترین کاهش ویسکوزیته با {best_fluid['oxide']} حاصل می‌شود "
                f"(ویسکوزیته جدید: {best_fluid['new_viscosity_Pas']} Pa.s، تغییر {best_fluid['delta_viscosity_pct']}٪)؛ "
                f"و بیشترین افزایش ظرفیت گوگردزدایی با {best_desulf['oxide']} به دست می‌آید "
                f"(log Cs جدید: {best_desulf['new_log_Cs']}، تغییر {best_desulf['delta_log_Cs']:+})."
            )

        if any(k in q for k in ["نسوز", "خوردگی", "سایش", "mgo", "feo", "اکسید", "آخال", "refractory"]):
            insights.append(
                f"پایش نسوز و اکسیداسیون: میزان MgO برابر {eval_data['weight_percent']['MgO']}% "
                f"(بازه ایمن حفاظت از نسوز منیزیت-کربنی حدود ۶ تا ۱۰٪) و مجموع FeO+MnO برابر "
                f"{eval_data['FeO_plus_MnO']}% است (در تصفیه احیایی پاتیل ترجیحاً زیر ۲٪ نگه داشته می‌شود)."
            )

        if any(
            k in q
            for k in [
                "بازیافت", "راه‌سازی", "راهسازی", "بتن", "خودترمیم", "فلوراید", "استاندارد",
                "ملات", "ساختمان", "پودر", "سرد", "پایداری", "c2s", "recycling", "concrete"
            ]
        ):
            gc = eval_data.get("green_concrete_screening", {})
            insights.append(
                f"ارزیابی پایداری، بتن سبز و بازیافت: مدول هیدرولیکی HM={gc.get('hydraulic_modulus')}، "
                f"شاخص پتانسیل خودترمیم‌شوندگی {gc.get('self_healing_score')}% ({gc.get('self_healing_level')})، "
                f"ریسک شستشوی فلوراید در سطح «{gc.get('fluoride_leaching_risk')}» و ریسک پودرشوندگی "
                f"(تبدیل beta-C2S به gamma-C2S) در سطح {eval_data['dusting_risk_level']} است. "
                f"با CaO={eval_data['weight_percent']['CaO']}% و CaF2={eval_data['weight_percent']['CaF2']}%، "
                "پیش از مصرف در بتن یا راه‌سازی باید کنترل نرخ سرد شدن (فاز آمورف)، آزمون انبساط حجمی (آهک آزاد) "
                "و در صورت حضور CaF2، آزمون شستشوی فلوراید انجام شود."
            )

        if any(
            k in q
            for k in [
                "کوره", "بازگشت", "داخلی", "بریکت", "eaf", "lf", "bof", "کنورتر",
                "زینتر", "بلند", "کلینکر", "القایی", "بازیافت", "recycling"
            ]
        ):
            fr = eval_data.get("furnace_recycling", {})
            if fr:
                rej_txt = "؛ ".join(
                    f"{r['furnace_short']} ({r['reason']})" for r in fr.get("rejected_furnaces", [])
                )
                insights.append(
                    f"ارزیابی چندکوره‌ای بازگشت سرباره: بهترین کوره مقصد «{fr['target_furnace']}» "
                    f"(وضعیت: {fr['primary_status']} | سقف مصرف: {fr['dosage_limit']}) است. "
                    f"افزودنی‌های تکمیلی: {fr['required_additives_short']}. "
                    f"آماده‌سازی فیزیکی: {fr['handling_requirement']} "
                    f"وضعیت گوگرد: {fr['sulfur_note']}"
                    + (f" گزینه‌های نامناسب/ممنوع: {rej_txt}." if rej_txt else "")
                )

        if any(k in q for k in ["مدل", "دقت", "r2", "دیتا", "یادگیری", "آموزش", "model", "accuracy"]):
            tm = self.engine.metadata.get("test_metrics", {})
            gkf = self.engine.metadata.get("cv_comparison", {}).get("best_model_group_kfold_5f", {})
            insights.append(
                f"مشخصات مدل پیش‌بینی: {eval_data['model_used']} آموزش‌دیده روی تبدیل لگاریتمی ویسکوزیته (ln eta) "
                f"با دقت آزمون Holdout برابر R2={tm.get('Test_R2', 'N/A')} و MAPE={tm.get('MAPE_%', 'N/A')}% "
                f"و دقت GroupKFold روی ترکیب‌های دیده‌نشده برابر R2={gkf.get('R2', 'N/A')} (MAPE={gkf.get('MAPE_%', 'N/A')}%)."
            )

        return insights

    def _format_local_report(
        self,
        user_query: str,
        eval_data: dict,
        additive_summary: list[dict],
        rag_sources: Optional[list[dict]] = None,
    ) -> str:
        """تولید گزارش تخصصی، ساختاریافته و مستند به اعداد واقعی، ارزیاب چندکوره‌ای و پایگاه دانش RAG در حالت آفلاین."""
        ci_low = eval_data.get("viscosity_ci_low_Pas")
        ci_high = eval_data.get("viscosity_ci_high_Pas")
        ci_str = f" | بازه اطمینان ۹۰٪ Conformal: `[{ci_low}, {ci_high}] Pa.s`" if ci_low is not None else ""
        ds = eval_data.get("desulfurization", {})
        gc = eval_data.get("green_concrete_screening", {})

        lines = [
            "### گزارش تصمیم‌یار متالورژیکی سرباره کوره پاتیل (LFS)",
            f"- **درخواست کاربر:** {user_query.strip() if user_query else 'ارزیابی جامع سرباره'}",
            f"- **مدل پیش‌بینی ویسکوزیته:** `{eval_data['model_used']}` | **وضعیت دامنه داده:** {'درون دامنه معتبر' if eval_data['in_domain'] else 'خارج از دامنه (برون‌یابی)'}",
            f"- **دمای فرآیند:** {eval_data['temperature_C']} °C ({eval_data['temperature_K']} K)",
            f"- **ویسکوزیته پیش‌بینی‌شده:** **{eval_data['predicted_viscosity_Pas']} Pa.s** ({eval_data['predicted_viscosity_Poise']} Poise){ci_str}",
            f"- **بازیسیته نوری:** استاندارد (Duffy-Ingram) = `{eval_data['optical_basicity']}` | تصحیح‌شده (Mills) = `{eval_data['optical_basicity_corrected']}`",
            f"- **شاخص‌های بازیسیته و تصفیه:** B2 (CaO/SiO2) = `{eval_data['basicity_CaO_SiO2']}` | B3 = `{eval_data['basicity_B3']}` | شاخص مانسمان = `{eval_data['mannesmann_index']}`",
            f"- **ظرفیت و تخمین گوگردزدایی:** `log Cs = {eval_data['estimated_log_Cs']}` | `Ls = {ds.get('Ls', 'N/A')}` | حذف تعادلی = `{ds.get('removed_s_kg', 'N/A')} kg` ({ds.get('desulfurization_pct', 'N/A')}%) | `FeO + MnO` = `{eval_data['FeO_plus_MnO']}%`",
            f"- **غربالگری بتن سبز و خودترمیم‌شونده:** `HM = {gc.get('hydraulic_modulus', 'N/A')}` | خودترمیم‌شوندگی = `{gc.get('self_healing_score', 'N/A')}%` ({gc.get('self_healing_level', 'N/A')}) | ریسک فلوراید = `{gc.get('fluoride_leaching_risk', 'N/A')}`",
        ]

        if eval_data["ood_warnings"]:
            lines.append("\n**هشدار خروج از دامنه آموزش مدل (OOD):**")
            for w in eval_data["ood_warnings"]:
                lines.append(f"- {w}")

        targeted = self._targeted_local_insights(user_query, eval_data, additive_summary)
        if targeted:
            lines.append("\n**پاسخ هدفمند به پرسش شما:**")
            for tip in targeted:
                lines.append(f"- {tip}")

        if rag_sources:
            lines.append("\n**مستندات و حدود استاندارد بازیابی‌شده از پایگاه دانش (RAG):**")
            for src in rag_sources[:3]:
                snippet = src["text"].replace("\n", " ").strip()
                if len(snippet) > 320:
                    snippet = snippet[:320].rsplit(" ", 1)[0] + "..."
                lines.append(f"- **[{src['source_file']} | {src['section']}]:** {snippet}")

        lines.append("\n**تحلیل عملکرد تصفیه در کوره پاتیل:**")
        for item in eval_data["refining_assessment"]:
            lines.append(f"- {item}")

        fr = eval_data.get("furnace_recycling", {})
        if fr:
            lines.append("\n**ارزیاب چندکوره‌ای بازگشت سرباره به کوره (Multi-Furnace Router):**")
            lines.append(
                f"- **بهترین کوره مقصد:** {fr['target_furnace']} | **وضعیت:** {fr['primary_status']} | **سقف مصرف:** {fr['dosage_limit']}"
            )
            lines.append(f"- **دلیل فنی:** {fr['rationale']}")
            lines.append(f"- **افزودنی‌های تکمیلی:** {' ؛ '.join(fr['required_additives'])}")
            lines.append(f"- **آماده‌سازی فیزیکی:** {fr['handling_requirement']}")
            lines.append(f"- **وضعیت گوگرد سرباره:** {fr['sulfur_note']}")
            lines.append(f"- **هشدار کلیدی:** {fr['key_warning']}")
            if fr.get("rejected_furnaces"):
                rej_list = " | ".join(
                    f"{r['furnace_short']}: {r['reason']}" for r in fr["rejected_furnaces"]
                )
                lines.append(f"- **کوره‌های نامناسب/ممنوع و دلیل رد شدن:** {rej_list}")

        lines.append("\n**پیشنهاد مسیر بازیافت و پایدارسازی:**")
        for rec in eval_data["recycling_recommendations"]:
            lines.append(f"- {rec}")

        return "\n".join(lines)

    def _call_gemini_with_retry(
        self,
        user_content: str,
        system_instruction: str,
        max_retries: int = 2,
        base_delay: float = 1.5,
    ):
        """فراخوانی مدل Gemini با تلاش مجدد و سوئیچ خودکار به مدل پشتیبان هنگام شلوغی سرور (503/429)."""
        fallback_model = (
            "gemini-3.5-flash-lite"
            if self.model_name != "gemini-3.5-flash-lite"
            else "gemini-3.8-flash"
        )
        candidate_models = [self.model_name, fallback_model]
        last_exc = None

        for m_name in candidate_models:
            for attempt in range(1, max_retries + 1):
                try:
                    resp = self._client.models.generate_content(
                        model=m_name,
                        contents=user_content,
                        config={"system_instruction": system_instruction, "temperature": 0.2},
                    )
                    if resp and resp.text:
                        return resp, m_name
                except Exception as exc:
                    last_exc = exc
                    err_lower = str(exc).lower()
                    is_transient = any(
                        code in err_lower
                        for code in ("503", "429", "unavailable", "overloaded", "resource_exhausted", "high demand")
                    )
                    if is_transient:
                        if attempt < max_retries:
                            time.sleep(base_delay * attempt)
                            continue
                        break  # رفتن به مدل پشتیبان
                    raise

        if last_exc:
            raise last_exc
        return None, self.model_name
    
    def ask(
        self,
        prompt: str,
        CaO: Optional[float] = None,
        Al2O3: Optional[float] = None,
        SiO2: Optional[float] = None,
        CaF2: float = 0.0,
        MgO: float = 0.0,
        FeO: float = 0.0,
        MnO: float = 0.0,
        temperature: float = 1600.0,
        chat_history: Optional[list[dict]] = None,
        use_rag: bool = True,
        rag_top_k: int = 3,
        slag_sulfur_wt: Optional[float] = None,
    ) -> dict:
        """
        چرخه کامل تصمیم‌گیری ایجنت:
        1. اجرای موتور محاسبات متالورژیکی + یادگیری ماشین + ارزیاب چندکوره‌ای
        2. اجرای شبیه‌ساز حساسیت افزودنی‌ها (+5 kg / 100 kg slag)
        3. بازیابی اسناد و استانداردهای مرتبط از پایگاه دانش (RAG)
        4. تولید پاسخ تحلیلی از طریق Gemini Flash با Retry خودکار (یا موتور خبره آفلاین)
        """
        base_comp = {
            "CaO": 52.0 if CaO is None else CaO,
            "Al2O3": 18.0 if Al2O3 is None else Al2O3,
            "SiO2": 14.0 if SiO2 is None else SiO2,
            "CaF2": CaF2,
            "MgO": MgO,
            "FeO": FeO,
            "MnO": MnO,
        }

        tool_output = self.run_evaluation_tool(
            **base_comp, temperature=temperature, slag_sulfur_wt=slag_sulfur_wt
        )
        additive_summary = self.run_additive_advisor(
            base_comp=base_comp, temperature=temperature, dose_kg_per_100kg=5.0
        )

        rag_sources: list[dict] = []
        if use_rag:
            rag_query = self._build_contextual_rag_query(prompt, tool_output)
            rag_sources = self.rag.retrieve(rag_query, top_k=rag_top_k)

        rag_context_text = (
            self.rag.format_context_for_prompt(rag_sources)
            if use_rag
            else "پایگاه دانش غیرفعال است."
        )

        if self._client is not None:
            try:
                system_instruction = (
                    "تو یک مهندس ارشد متالورژی استخراجی و دستیار تصمیم‌یار کوره پاتیل (LFS) هستی. "
                    "پاسخ‌هایت را به فارسی روان، علمی، رسمی و دقیق بنویس و از ایموجی استفاده نکن. "
                    "قوانین الزامی:\n"
                    "1. همه اعداد (ویسکوزیته، بازه اطمینان ۹۰٪ Conformal، OB، log Cs، ΔS، مدول هیدرولیکی، "
                    "شاخص خودترمیم‌شوندگی، ریسک فلوراید، شاخص مانسمان، ریسک پودرشوندگی و اثر افزودنی‌ها) را "
                    "دقیقاً مطابق خروجی JSON ابزارها نقل کن و هرگز عددسازی نکن.\n"
                    "2. اگر در خروجی ابزار هشدار خروج از دامنه (ood_warnings) وجود داشت، حتماً به کاربر گوشزد کن.\n"
                    "3. هنگام پیشنهاد اصلاح ترکیب، به نتایج واقعی شبیه‌سازی افزودنی‌ها (+5 kg/100 kg) استناد کن "
                    "و تعادل بین سیالیت، گوگردزدایی، حفاظت از نسوز (MgO) و ملاحظات زیست‌محیطی (CaF2) را لحاظ کن.\n"
                    "4. برای حدود استانداردها (سیمان، بتن سبز/خودترمیم‌شونده، شستشوی فلوراید، راه‌سازی، اختلاط گرم و مسیریابی کوره‌ها) "
                    "صرفاً به اسناد بازیابی‌شده از پایگاه دانش (RAG) استناد کن و نام فایل و بخش منبع را داخل پرانتز ذکر کن. "
                    "اگر عدد یا بند استانداردی در اسناد بازیابی‌شده وجود ندارد، از حافظه خود شماره استاندارد جعلی نساز.\n"
                    "5. برای بازیافت، به ریسک پودرشوندگی gamma-C2S، آهک آزاد، آزمون‌های پایداری و این نکته اشاره کن که "
                    "غربالگری بتن سبز فعلی مبتنی بر ترکیب شیمیایی است و نرخ سرد شدن و فاز آمورف نیز تعیین‌کننده‌اند.\n"
                    "6. برای فرمول‌های شیمیایی، واحدها، نسبت‌ها و عبارات ساده هرگز از فرمت LaTeX و علامت $ یا $$ استفاده نکن؛ "
                    "همه آن‌ها را به‌صورت متن ساده انگلیسی و تمیز بنویس (مثل CaO، Al2O3، SiO2، CaF2، MgO، f-CaO، "
                    "beta-C2S، gamma-C2S، log Cs = -2.069 و 1.5 < CaF2 <= 4.0 wt%) تا متن در چت فارسی و هنگام کپی‌کردن به‌هم نریزد.\n"
                    "7. برای مسیر بازگشت سرباره به کوره‌ها، دقیقاً به فیلد furnace_recycling در JSON استناد کن: "
                    "بهترین کوره مقصد (primary_recommendation)، سقف مصرف، افزودنی‌های تکمیلی، الزام آماده‌سازی فیزیکی "
                    "(بازگشت داغ/بریکت‌سازی یا خردایش)، وضعیت گوگرد سرباره (در صورت ثبت‌نشدن حتماً قید آزمایشگاهی بودن آن را ذکر کن) "
                    "و دلیل رد شدن کوره‌های نامناسب (مانند کوره القایی با نسوز اسیدی یا محدودیت CaF2 >= 1% در زینتر/کوره سیمان) را شفاف بیان کن."
                )

                history_text = ""
                if chat_history:
                    recent = chat_history[-4:]
                    formatted = [
                        f"{'کاربر' if m.get('role') == 'user' else 'دستیار'}: {str(m.get('content', ''))[:300]}"
                        for m in recent
                    ]
                    history_text = "خلاصه گفت‌وگوی اخیر:\n" + "\n".join(formatted) + "\n\n"

                payload = {
                    "slag_evaluation": tool_output,
                    "additive_sensitivity_5kg_per_100kg": additive_summary,
                }

                user_content = (
                    f"{history_text}"
                    f"پرسش فعلی کاربر: {prompt}\n\n"
                    f"اسناد و استانداردهای بازیابی‌شده از پایگاه دانش (RAG):\n"
                    f"{rag_context_text}\n\n"
                    f"خروجی دقیق ابزارهای محاسباتی و شبیه‌سازی (JSON):\n"
                    f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
                )

                response, used_model = self._call_gemini_with_retry(user_content, system_instruction)

                if response and response.text:
                    return {
                        "mode": "gemini_agent",
                        "llm_model": used_model,
                        "warning": None,
                        "tool_output": tool_output,
                        "additive_summary": additive_summary,
                        "rag_sources": rag_sources,
                        "answer": response.text,
                    }
            except Exception as exc:
                err_msg = f"خطای اتصال/فراخوانی Gemini API (بازگشت به حالت آفلاین): {exc}"
                return {
                    "mode": "local_fallback",
                    "llm_model": self.model_name,
                    "warning": err_msg,
                    "tool_output": tool_output,
                    "additive_summary": additive_summary,
                    "rag_sources": rag_sources,
                    "answer": self._format_local_report(prompt, tool_output, additive_summary, rag_sources),
                }

        return {
            "mode": "local_fallback",
            "llm_model": self.model_name,
            "warning": self.init_warning,
            "tool_output": tool_output,
            "additive_summary": additive_summary,
            "rag_sources": rag_sources,
            "answer": self._format_local_report(prompt, tool_output, additive_summary, rag_sources),
        }


if __name__ == "__main__":
    import google.genai as genai_pkg

    agent = LadleSlagDecisionAgent()
    status = agent.get_status()
    res = agent.ask(
        prompt="این سرباره برای بازگشت به کدام کوره مناسب‌تر است، چه افزودنی و آماده‌سازی فیزیکی لازم دارد و چرا برخی کوره‌ها رد می‌شوند؟",
        CaO=52.0,
        Al2O3=18.0,
        SiO2=14.0,
        MgO=8.0,
        CaF2=3.0,
        FeO=1.5,
        MnO=0.5,
        temperature=1600.0,
        use_rag=True,
        slag_sulfur_wt=None,
    )

    fr = res["tool_output"]["furnace_recycling"]
    print("=" * 72)
    print("DECISION AGENT + RAG + MULTI-FURNACE ROUTER SELF-TEST")
    print(f"SDK Version     : {getattr(genai_pkg, '__version__', 'unknown')}")
    print(f"Key Prefix      : {agent.api_key[:6]} | Length: {len(agent.api_key)}")
    print(f"Agent Mode      : {res['mode']} | LLM: {res['llm_model']}")
    print(f"ML Model        : {status['ml_model']} (Test R2: {status['ml_test_r2']})")
    print(f"RAG Index       : {status['rag_docs']} docs | {status['rag_chunks']} chunks")
    print(f"Primary Furnace : {fr['target_furnace_short']} ({fr['primary_status']}) | {fr['dosage_limit']}")
    print("Retrieved Sources:")
    for s in res["rag_sources"]:
        print(f"  - {s['source_file']} | {s['section']} (score={s['score']})")
    if res.get("warning"):
        print(f"EXACT ERROR     : {res['warning']}")
    else:
        print(f"SUCCESS         : Online grounded response received ({len(res['answer'])} chars)")
    print("-" * 72)
    print("ADDITIVE SENSITIVITY TOOL (+5 kg per 100 kg base slag):")
    for row in res["additive_summary"]:
        print(
            f"  - {row['oxide']:5s} -> new wt%: {row['new_wt_pct']:5.2f}% | "
            f"Vis: {row['new_viscosity_Pas']:.4f} Pa.s ({row['delta_viscosity_pct']:+5.1f}%) | "
            f"log Cs: {row['new_log_Cs']:+.3f} ({row['delta_log_Cs']:+.3f}) | "
            f"Mannesmann: {row['new_mannesmann']:.3f} | InDomain: {row['in_domain']}"
        )
    print("=" * 72)
