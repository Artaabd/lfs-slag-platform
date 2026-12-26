import json
import math
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution


class LadleSlagMetallurgyEngine:
    """
    موتور محاسبات متالورژیکی، یادگیری ماشین، عدم قطعیت Conformal، غربالگری بتن سبز/خودترمیم‌شونده،
    ارزیاب ماژولار چندکوره‌ای بازگشت سرباره، تخمین گوگردزدایی (ΔS)، تحلیل حساسیت کسر جامد (Einstein-Roscoe)
    و بهینه‌سازی معکوس اقتصادی برای سرباره کوره پاتیل (LFS).
    """

    OXIDE_PROPERTIES = {
        "CaO":   {"molar_mass": 56.077,  "n_anion": 1.0, "lambda": 1.000},
        "MgO":   {"molar_mass": 40.304,  "n_anion": 1.0, "lambda": 0.780},
        "Al2O3": {"molar_mass": 101.961, "n_anion": 3.0, "lambda": 0.605},
        "SiO2":  {"molar_mass": 60.084,  "n_anion": 2.0, "lambda": 0.480},
        "CaF2":  {"molar_mass": 78.075,  "n_anion": 1.0, "lambda": 0.430},
        "FeO":   {"molar_mass": 71.844,  "n_anion": 1.0, "lambda": 1.000},
        "MnO":   {"molar_mass": 70.937,  "n_anion": 1.0, "lambda": 0.950},
    }

    OXIDE_ORDER = ["CaO", "Al2O3", "SiO2", "MgO", "CaF2", "FeO", "MnO"]
    ADDITIVE_OXIDES = ["CaO", "Al2O3", "CaF2", "MgO", "SiO2"]

    DEFAULT_ADDITIVE_PRICES_USD_KG = {
        "CaO": 0.14,    # آهک پخته (~140 $/ton)
        "Al2O3": 0.45,  # بوکسیت کلسینه / آلومینا (~450 $/ton)
        "CaF2": 0.55,   # فلوئورین (~550 $/ton)
        "MgO": 0.38,    # منیزیا / دولومیت پخته (~380 $/ton)
        "SiO2": 0.08,   # سیلیس (~80 $/ton)
    }

    def __init__(self, models_dir: Optional[Path] = None):
        base_dir = Path(__file__).resolve().parent.parent
        self.models_dir = Path(models_dir) if models_dir else (base_dir / "models")
        self.model_path = self.models_dir / "best_viscosity_model.pkl"
        self.q05_path = self.models_dir / "viscosity_q05_model.pkl"
        self.q95_path = self.models_dir / "viscosity_q95_model.pkl"
        self.metadata_path = self.models_dir / "model_metadata.json"

        self.model = None
        self.q05_model = None
        self.q95_model = None
        self.metadata = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """بارگذاری مدل اصلی، متادیتای کالیبراسیون Conformal و مدل‌های پشتیبان."""
        if self.metadata_path.exists():
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
            except Exception:
                self.metadata = {}

        if self.model_path.exists():
            try:
                self.model = joblib.load(self.model_path)
            except Exception:
                self.model = None

        if self.q05_path.exists() and self.q95_path.exists():
            try:
                self.q05_model = joblib.load(self.q05_path)
                self.q95_model = joblib.load(self.q95_path)
            except Exception:
                self.q05_model = None
                self.q95_model = None

    @staticmethod
    def normalize_composition(comp: dict[str, float]) -> dict[str, float]:
        """نرمال‌سازی درصد وزنی اکسیدها به مجموع ۱۰۰٪."""
        clean = {k: max(0.0, float(v)) for k, v in comp.items()}
        total = sum(clean.values())
        if total <= 0:
            raise ValueError("مجموع درصد وزنی اکسیدها باید بزرگ‌تر از صفر باشد.")
        return {k: round((v / total) * 100.0, 3) for k, v in clean.items()}

    def wt_to_mole_fractions(
        self, wt_comp: dict[str, float], subset: Optional[list[str]] = None
    ) -> dict[str, float]:
        """تبدیل درصد وزنی (wt%) به کسر مولی (Mole Fraction)."""
        keys = subset if subset is not None else list(wt_comp.keys())
        moles = {}
        for ox in keys:
            wt = wt_comp.get(ox, 0.0)
            if ox in self.OXIDE_PROPERTIES and wt > 0:
                moles[ox] = wt / self.OXIDE_PROPERTIES[ox]["molar_mass"]
            else:
                moles[ox] = 0.0

        total_moles = sum(moles.values())
        if total_moles <= 0:
            return {ox: 0.0 for ox in keys}
        return {ox: round(m / total_moles, 4) for ox, m in moles.items()}

    def calculate_optical_basicity(
        self, wt_comp: dict[str, float]
    ) -> tuple[float, float, dict[str, float]]:
        """محاسبه بازیسیته نوری استاندارد (Duffy & Ingram) و تصحیح‌شده Mills (1993)."""
        mole_fractions = self.wt_to_mole_fractions(wt_comp)
        if sum(mole_fractions.values()) <= 0:
            return 0.65, 0.62, {}

        num_std, den_std = 0.0, 0.0
        for ox, x_i in mole_fractions.items():
            if x_i <= 0 or ox not in self.OXIDE_PROPERTIES:
                continue
            props = self.OXIDE_PROPERTIES[ox]
            eq = x_i * props["n_anion"]
            num_std += eq * props["lambda"]
            den_std += eq
        ob_std = num_std / den_std if den_std > 0 else 0.65

        x_corr = dict(mole_fractions)
        charge_need = x_corr.get("Al2O3", 0.0)

        used_cao = min(x_corr.get("CaO", 0.0), charge_need)
        x_corr["CaO"] = x_corr.get("CaO", 0.0) - used_cao
        rem_need = charge_need - used_cao

        if rem_need > 0:
            used_mgo = min(x_corr.get("MgO", 0.0), rem_need)
            x_corr["MgO"] = x_corr.get("MgO", 0.0) - used_mgo

        num_corr, den_corr = 0.0, 0.0
        for ox, x_i in x_corr.items():
            if x_i <= 0 or ox not in self.OXIDE_PROPERTIES:
                continue
            props = self.OXIDE_PROPERTIES[ox]
            eq = x_i * props["n_anion"]
            num_corr += eq * props["lambda"]
            den_corr += eq
        ob_corr = num_corr / den_corr if den_corr > 0 else ob_std

        return round(ob_std, 4), round(ob_corr, 4), mole_fractions

    @staticmethod
    def calculate_log_sulfide_capacity(ob: float, temp_k: float) -> float:
        """محاسبه ظرفیت گوگردزدایی (log Cs) با رابطه Sosinsky & Sommerville (1986)."""
        log_cs = ((22690.0 - 54640.0 * ob) / temp_k) + (43.6 * ob) - 25.2
        return round(log_cs, 3)

    # ==========================================
    # تخمین جرم گوگرد حذف‌شده در کوره پاتیل (ΔS)
    # ==========================================
    @staticmethod
    def estimate_desulfurization(
        log_cs: float,
        temp_k: float,
        a_O: float = 0.0005,
        slag_ratio_kg_per_ton: float = 15.0,
        initial_s_ppm: float = 250.0,
        melt_weight_ton: float = 100.0,
        f_s: float = 1.0,
    ) -> dict:
        """
        تخمین تعادلی نسبت توزیع گوگرد (Ls) و جرم گوگرد حذف‌شده (ΔS) در کوره پاتیل:
            log10(Ls) = log10(Cs) - log10(a_O) + log10(f_s) - 935/T(K) + 1.375
            [S]_final = [S]_initial / (1 + (W_slag / W_steel) * Ls)
        مقادیر پیش‌فرض صنعتی: a_O=0.0005 (فولاد آلومینیوم‌کشته)، 15 kg/ton سرباره، 250 ppm گوگرد اولیه، ذوب 100 تن.
        """
        t_k = max(float(temp_k), 1200.0)
        a_o_safe = max(float(a_O), 1e-6)
        f_s_safe = max(float(f_s), 0.1)
        s_init = max(0.0, float(initial_s_ppm))
        slag_ratio = max(0.0, float(slag_ratio_kg_per_ton))
        w_ton = max(0.1, float(melt_weight_ton))

        log_ls = float(log_cs) - math.log10(a_o_safe) + math.log10(f_s_safe) - (935.0 / t_k) + 1.375
        log_ls_clamped = max(-3.0, min(5.0, log_ls))
        ls_val = 10.0 ** log_ls_clamped

        slag_mass_frac = slag_ratio / 1000.0
        denom = 1.0 + slag_mass_frac * ls_val
        s_final = s_init / denom if denom > 0 else s_init
        delta_s_ppm = max(0.0, s_init - s_final)
        desulf_pct = (delta_s_ppm / s_init * 100.0) if s_init > 0 else 0.0

        # 1 ppm = 1 g/ton = 0.001 kg/ton
        removed_s_kg = delta_s_ppm * w_ton * 1e-3

        return {
            "a_O": a_o_safe,
            "slag_ratio_kg_per_ton": slag_ratio,
            "initial_s_ppm": round(s_init, 1),
            "melt_weight_ton": w_ton,
            "log_Ls": round(log_ls, 3),
            "Ls": round(ls_val, 2),
            "final_s_ppm": round(s_final, 1),
            "delta_s_ppm": round(delta_s_ppm, 1),
            "desulfurization_pct": round(desulf_pct, 2),
            "removed_s_kg": round(removed_s_kg, 2),
            "note": "تخمین تعادلی ترمودینامیکی با فرض گوگرد اولیه ناچیز سرباره تازه و f_S=1؛ تحقق عملی وابسته به شدت همزدن آرگون و زمان تصفیه است.",
        }

    def simulate_desulfurization_kinetics(
        self,
        predicted_viscosity_Pas: float,
        log_Cs: float,
        temperature_C: float = 1600.0,
        oxygen_activity: float = 0.0005,
        slag_ratio_kg_per_ton: float = 15.0,
        initial_S_ppm: float = 250.0,
        melt_weight_ton: float = 100.0,
        argon_flow_NL_min: float = 400.0,
        bath_depth_m: float = 2.8,
        refining_time_min: float = 20.0,
        max_time_min: float = 45.0,
        f_S: float = 1.0,
        k_calibration_factor: float = 1.0,
    ) -> dict:
        """
        مدل سینتیکی مرتبه اول گوگردزدایی در کوره پاتیل مبتنی بر:
        - انرژی همزدن آرگون (Pluschkell / Sundberg)
        - دو رژیم انتقال جرم زیر و بالای آستانه امولسیفیکاسیون (60 W/ton)
        - تئوری دو-فیلمی متصل به ویسکوزیته مؤثر سرباره (k_s ~ eta^-0.5) و Ls
        - موازنه جرم پاتیل بسته با جرم محدود سرباره
        """
        temp_K = float(temperature_C) + 273.15

        # ۱) حد تعادلی ترمودینامیکی
        log_Ls = (
            float(log_Cs)
            - math.log10(max(float(oxygen_activity), 1e-7))
            + math.log10(max(float(f_S), 1e-4))
            - (935.0 / temp_K)
            + 1.375
        )
        Ls = 10.0 ** max(-3.0, min(5.0, log_Ls))
        r_slag = max(float(slag_ratio_kg_per_ton), 0.1) / 1000.0
        init_s = max(0.0, float(initial_S_ppm))
        S_eq_ppm = init_s / (1.0 + r_slag * Ls)

        # ۲) توان همزدن ویژه آرگون (W/ton)
        Q_Nm3_min = max(float(argon_flow_NL_min), 1.0) / 1000.0
        w_ton = max(float(melt_weight_ton), 1.0)
        h_m = max(float(bath_depth_m), 0.5)
        eps_W_ton = (14.23 * Q_Nm3_min * temp_K / w_ton) * math.log10(1.0 + h_m / 1.48)

        # ۳) رژیم همزدن و ثابت سرعت سمت فلز k_m (1/min)
        eps_crit = 60.0
        c_m = 0.0245 * max(float(k_calibration_factor), 0.1)
        if eps_W_ton < eps_crit:
            k_m = c_m * (eps_W_ton ** 0.25)
            stirring_regime = "همزدن آرام تا متوسط (زیر آستانه امولسیفیکاسیون)"
        else:
            k_m = c_m * (eps_crit ** 0.25) * ((eps_W_ton / eps_crit) ** 0.90)
            stirring_regime = "همزدن شدید / امولسیفیکاسیون سرباره-فلز (بالای ۶۰ W/ton)"

        # ۴) کوپل شدن با ویسکوزیته مؤثر سرباره (تئوری دو-فیلمی: k_s ~ eta^-0.5)
        eta_eff = max(float(predicted_viscosity_Pas), 0.01)
        eta_ref = 0.10
        k_s = 0.12 * k_m * ((eta_ref / eta_eff) ** 0.5)
        rho_ratio = 2.5

        res_metal = 1.0 / max(k_m, 1e-9)
        res_slag = rho_ratio / max(Ls * k_s, 1e-9)
        k_ov = 1.0 / (res_metal + res_slag)
        slag_resistance_pct = (res_slag / (res_metal + res_slag)) * 100.0

        # ثابت سرعت ظاهری پاتیل بسته
        k_app = k_ov * (1.0 + 1.0 / max(r_slag * Ls, 1e-9))

        # ۵) محاسبه گوگرد در زمان تصفیه و تولید منحنی زمانی
        t_eval = max(0.0, float(refining_time_min))
        t_max = max(float(max_time_min), t_eval + 5.0, 10.0)
        S_t_ppm = S_eq_ppm + (init_s - S_eq_ppm) * math.exp(-k_app * t_eval)

        dS_kin_ppm = max(0.0, init_s - S_t_ppm)
        dS_eq_ppm = max(0.0, init_s - S_eq_ppm)
        kin_eff_pct = (dS_kin_ppm / init_s * 100.0) if init_s > 0 else 0.0
        eq_eff_pct = (dS_eq_ppm / init_s * 100.0) if init_s > 0 else 0.0
        approach_to_eq_pct = (dS_kin_ppm / dS_eq_ppm * 100.0) if dS_eq_ppm > 1e-6 else 100.0
        removed_S_kin_kg = dS_kin_ppm * w_ton * 1e-3
        t90_min = math.log(10.0) / max(k_app, 1e-9)

        n_steps = int(round(t_max)) + 1
        time_grid = [float(t) for t in range(n_steps)]
        S_curve_ppm = [
            round(S_eq_ppm + (init_s - S_eq_ppm) * math.exp(-k_app * t), 2)
            for t in time_grid
        ]

        warnings_list = []
        if eps_W_ton < 20.0:
            warnings_list.append(
                "توان همزدن پایین (<20 W/ton): انتقال جرم کند است و برای گوگردزدایی عمیق نیاز به افزایش دبی آرگون یا زمان بیشتر است."
            )
        if eps_W_ton > 100.0:
            warnings_list.append(
                "هشدار باز شدن چشم سرباره (Slag Eye > 100 W/ton): ریسک جذب مجدد اکسیژن و نیتروژن از هوا، افت راندمان و تشدید فرسایش نسوز پاتیل."
            )
        if slag_resistance_pct >= 30.0:
            warnings_list.append(
                f"مقاومت سمت سرباره بالاست ({slag_resistance_pct:.1f}%): ویسکوزیته بالا یا Ls پایین سرعت گوگردزدایی را محدود کرده است."
            )

        limiting_step = (
            "کنترل‌شده توسط فاز سرباره (Slag-Side Controlled)"
            if slag_resistance_pct > 50.0
            else (
                "کنترل مختلط فلز و سرباره (Mixed Control)"
                if slag_resistance_pct >= 25.0
                else "کنترل‌شده توسط انتقال جرم فاز فلز (Metal-Side Controlled)"
            )
        )

        return {
            "stirring_power_W_ton": round(eps_W_ton, 1),
            "stirring_regime": stirring_regime,
            "limiting_step": limiting_step,
            "k_metal_per_min": round(k_m, 4),
            "k_overall_per_min": round(k_ov, 4),
            "k_apparent_per_min": round(k_app, 4),
            "slag_resistance_pct": round(slag_resistance_pct, 1),
            "Ls_equilibrium": round(Ls, 2),
            "S_initial_ppm": round(init_s, 1),
            "S_equilibrium_ppm": round(S_eq_ppm, 1),
            "S_at_time_ppm": round(S_t_ppm, 1),
            "refining_time_min": round(t_eval, 1),
            "kinetic_efficiency_pct": round(kin_eff_pct, 1),
            "equilibrium_efficiency_pct": round(eq_eff_pct, 1),
            "approach_to_equilibrium_pct": round(approach_to_eq_pct, 1),
            "removed_S_kinetic_kg": round(removed_S_kin_kg, 2),
            "t90_min": round(t90_min, 1),
            "time_grid_min": time_grid,
            "S_curve_ppm": S_curve_ppm,
            "warnings": warnings_list,
            "calibration_note": (
                "ضریب پایه انتقال جرم برای پاتیل صنعتی استاندارد (~100 تن) تنظیم شده است؛ "
                "برای دقت کارخانه‌ای، ضریب k با داده‌های واقعی همان پاتیل (تعداد و محل پوروس‌پلاگ) کالیبره می‌شود."
            ),
        }

    # ==========================================
    # غربالگری بتن سبز و خودترمیم‌شونده + ریسک فلوراید
    # ==========================================
    @staticmethod
    def evaluate_green_concrete_screening(wt: dict[str, float]) -> dict:
        """
        غربالگری اولیه تناسب سرباره برای بتن سبز و خودترمیم‌شونده صرفاً بر اساس ترکیب شیمیایی.
        شامل: مدول هیدرولیکی، شاخص پتانسیل خودترمیم‌شوندگی و ریسک شستشوی فلوراید.
        """
        cao = float(wt.get("CaO", 0.0))
        sio2 = float(wt.get("SiO2", 0.0))
        al2o3 = float(wt.get("Al2O3", 0.0))
        mgo = float(wt.get("MgO", 0.0))
        caf2 = float(wt.get("CaF2", 0.0))
        feo = float(wt.get("FeO", 0.0))
        mno = float(wt.get("MnO", 0.0))

        # ۱. مدول هیدرولیکی: HM = CaO / (SiO2 + Al2O3 + FeO)
        hm_denom = max(sio2 + al2o3 + feo, 0.1)
        hm = round(cao / hm_denom, 3)

        if 1.7 <= hm <= 2.3:
            hm_status = "مطلوب (بازه فعال هیدرولیکی ۱.۷ تا ۲.۳)"
        elif 1.3 <= hm < 1.7:
            hm_status = "هیدرولیکی نهفته / مکمل سیمانی (SCM)"
        elif hm > 2.3:
            hm_status = "بالا (ریسک آهک آزاد و انبساط حجمی؛ نیازمند اصلاح/هوادهی)"
        else:
            hm_status = "پایین (فعالیت هیدرولیکی محدود؛ نیازمند فعال‌سازی قلیایی)"

        # ۲. شاخص پتانسیل خودترمیم‌شوندگی (0 تا 100)
        b2 = cao / max(sio2, 0.1)
        c2s_prox = max(0.0, 1.0 - abs(b2 - 2.0) / 1.5)
        aluminate_term = 1.0 if (12.0 <= al2o3 <= 30.0 and cao >= 42.0) else (0.55 if al2o3 >= 8.0 else 0.25)

        sh_score = 30.0 + 35.0 * c2s_prox + 25.0 * aluminate_term
        if (cao + sio2 + al2o3) >= 78.0:
            sh_score += 8.0
        if mgo > 10.0:
            sh_score -= (mgo - 10.0) * 3.0
        if (feo + mno) > 4.0:
            sh_score -= ((feo + mno) - 4.0) * 2.5
        if caf2 > 3.5:
            sh_score -= (caf2 - 3.5) * 4.5
        sh_score = int(max(10, min(98, round(sh_score))))

        if sh_score >= 75:
            sh_level = "بالا"
        elif sh_score >= 55:
            sh_level = "متوسط"
        else:
            sh_level = "پایین"

        # ۳. شاخص ریسک شستشوی فلوراید (CaF2)
        if caf2 <= 1.5:
            fl_risk = "کم"
            fl_warning = (
                f"درصد CaF2 ({caf2:.2f}%) در محدوده ایمن است؛ ریسک شستشوی یون فلوراید و تاخیر غیرمجاز گیرش سیمان پایین ارزیابی می‌شود."
            )
        elif caf2 <= 4.0:
            fl_risk = "متوسط"
            fl_warning = (
                f"درصد CaF2 ({caf2:.2f}%) متوسط است؛ پیش از مصرف در بتن سبز یا زیرسازی، انجام آزمون شستشوی فلوراید (TCLP / EN 12457) و کنترل زمان گیرش الزامی است."
            )
        else:
            fl_risk = "بالا"
            fl_warning = (
                f"هشدار زیست‌محیطی: درصد CaF2 ({caf2:.2f}%) بالا است و ریسک جدی شستشوی فلوراید به منابع آب و اختلال در هیدراسیون/گیرش بتن وجود دارد؛ مصرف مستقیم بدون تثبیت شیمیایی توصیه نمی‌شود."
            )

        ready_for_green_concrete = (sh_score >= 60) and (fl_risk != "بالا") and (mgo <= 10.5)

        return {
            "hydraulic_modulus": hm,
            "hydraulic_modulus_formula": "HM = CaO / (SiO2 + Al2O3 + FeO)",
            "hydraulic_modulus_status": hm_status,
            "self_healing_score": sh_score,
            "self_healing_level": sh_level,
            "self_healing_basis": (
                f"نسبت CaO/SiO2 برابر {b2:.2f} (نزدیکی به پنجره تشکیل فاز C2S) و سهم آلومینا Al2O3={al2o3:.1f}% (تشکیل آلومینات‌های کلسیم)."
            ),
            "fluoride_leaching_risk": fl_risk,
            "fluoride_warning": fl_warning,
            "ready_for_green_concrete": ready_for_green_concrete,
            "chemistry_only_disclaimer": (
                "توجه: این غربالگری صرفاً مبتنی بر ترکیب شیمیایی (XRF) است. کارایی واقعی در بتن خودترمیم‌شونده به نرخ سرد شدن، درصد فاز آمورف/شیشه‌ای و ترکیب فازی واقعی (XRD) نیز وابسته است."
            ),
        }

    # ==========================================
    # ارزیاب ماژولار چندکوره‌ای بازگشت سرباره (Multi-Furnace Recycling Router)
    # ==========================================
    @staticmethod
    def recommend_furnace_recycling(
        wt: dict[str, float],
        dusting_risk_level: str,
        fluoride_leaching_risk: str = "متوسط",
        estimated_log_cs: Optional[float] = None,
        slag_sulfur_wt: Optional[float] = None,
    ) -> dict:
        """
        مسیریاب ماژولار بازگشت سرباره کوره پاتیل برای ۶ کوره مقصد:
        LF, EAF, BOF/LD, Sinter/BF, Cement Kiln, Induction Furnace.
        ورودی گوگرد سرباره (slag_sulfur_wt) اختیاری است؛ در صورت ثبت‌نشدن (None)،
        شرط گوگرد به‌صورت قید آزمایشگاهی صریح در خروجی درج می‌شود.
        """
        cao = float(wt.get("CaO", 0.0))
        sio2 = float(wt.get("SiO2", 0.0))
        al2o3 = float(wt.get("Al2O3", 0.0))
        mgo = float(wt.get("MgO", 0.0))
        caf2 = float(wt.get("CaF2", 0.0))
        feo_mno = float(wt.get("FeO", 0.0)) + float(wt.get("MnO", 0.0))
        b2 = round(cao / max(sio2, 0.1), 2)

        # وضعیت گوگرد سرباره (اختیاری + قید صریح در صورت ثبت‌نشدن)
        if slag_sulfur_wt is None:
            sulfur_measured = False
            sulfur_level = "ثبت‌نشده"
            sulfur_note = (
                "درصد گوگرد کل سرباره ثبت نشده است؛ اجرای نهایی در کوره‌های حساس به گوگرد (LF و BOF) "
                "منوط به تایید آزمایشگاهی گوگرد سرباره (ترجیحاً زیر ۰.۵ تا ۰.۸ درصد) است."
            )
        else:
            sulfur_measured = True
            s_val = max(0.0, float(slag_sulfur_wt))
            if s_val <= 0.5:
                sulfur_level = "مطلوب"
                sulfur_note = f"گوگرد ثبت‌شده سرباره ({s_val:.2f}%) زیر آستانه ۰.۵٪ و برای بازگشت به چرخه ایمن است."
            elif s_val <= 0.8:
                sulfur_level = "مرزی"
                sulfur_note = (
                    f"گوگرد ثبت‌شده سرباره ({s_val:.2f}%) در بازه مرزی ۰.۵ تا ۰.۸٪ است؛ "
                    "مصرف فقط با کنترل نسبت اختلاط و پایش تجمع گوگرد در چرخه بسته مجاز است."
                )
            else:
                sulfur_level = "بالا"
                sulfur_note = (
                    f"هشدار گوگرد بالا: گوگرد ثبت‌شده سرباره ({s_val:.2f}%) بالاتر از سقف ۰.۸٪ است؛ "
                    "بازگشت مستقیم به LF و BOF باعث برگشت گوگرد به مذاب می‌شود و نیازمند رقیق‌سازی یا خون‌گیری (Purge) است."
                )

        # منطق آماده‌سازی فیزیکی متصل به Dusting Risk برای تمام کوره‌ها
        high_dusting = "بالا" in str(dusting_risk_level)
        if high_dusting:
            handling_requirement = (
                "بازگشت داغ بدون نیاز به بایندر، یا در حالت سرد الزام به بریکت‌سازی با چسب "
                "(۳ تا ۶ درصد ملاس، سیمان یا سیلیکات سدیم) یا تزریق با لنس برای جلوگیری از هدررفت در سیستم غبارگیر."
            )
            handling_short = "بازگشت داغ یا بریکت‌سازی (۳–۶٪ بایندر) / تزریق لنس"
        else:
            handling_requirement = "در حالت سرد خردایش و سرند در ابعاد ۱۰ تا ۵۰ میلی‌متر کافی است."
            handling_short = "خردایش و سرند ۱۰ تا ۵۰ mm"

        # ---------- ۱. کوره پاتیل (LF) ----------
        lf_chem_ok = (15.0 <= al2o3 <= 35.0) and (sio2 < 15.0) and (b2 >= 2.5) and (feo_mno <= 4.0) and (caf2 <= 4.5)
        lf_adds = [
            "آهک تازه (CaO) برای بازیابی بازیسیته و گوگردزدایی",
            "اکسیژن‌زدا (آلومینیوم یا کلسیم‌کارباید) برای حفظ محیط احیایی پاتیل",
        ]
        lf_short_adds = ["آهک تازه", "اکسیژن‌زدا (Al/CaC2)"]
        if mgo < 7.5:
            lf_adds.append(f"دولومیت یا منیزیت (MgO={mgo:.1f}% < ۷.۵٪) برای حفاظت از نسوز MgO-C")
            lf_short_adds.append("دولومیت/منیزیت")
        lf_adds.append("کاهش شدید نیاز به بوکسیت و CaF2 تازه به دلیل وجود فازهای آلومیناتی پیش‌ذوب‌شده.")

        if lf_chem_ok and sulfur_level in ("مطلوب", "ثبت‌نشده"):
            lf_status = "بسیار مناسب"
            lf_score = 94 if sulfur_level == "مطلوب" else 91
            lf_dosage = "۲۰ تا ۴۰ درصد وزن سرباره جدید"
            lf_rationale = (
                f"Al2O3={al2o3:.1f}% (بازه ۱۵–۳۵٪)، SiO2={sio2:.1f}% (< ۱۵٪) و CaO/SiO2={b2:.2f}؛ "
                "ایده‌آل به عنوان پایه سرباره سنتزی پیش‌ذوب‌شده در پاتیل."
            )
        elif lf_chem_ok and sulfur_level == "مرزی":
            lf_status = "قابل استفاده با محدودیت"
            lf_score = 72
            lf_dosage = "۱۵ تا ۲۵ درصد وزن سرباره جدید (محدودشده به دلیل گوگرد مرزی)"
            lf_rationale = "ترکیب اکسیدی مناسب LF است اما به دلیل گوگرد مرزی (۰.۵–۰.۸٪) باید نسبت اختلاط محدود شود."
        elif sulfur_level == "بالا":
            lf_status = "نامناسب/ممنوع"
            lf_score = 25
            lf_dosage = "عدم توصیه مستقیم (گوگرد سرباره > ۰.۸٪)"
            lf_rationale = "گوگرد بالای سرباره ریسک شدید برگشت گوگرد به فولاد در محیط احیایی LF ایجاد می‌کند."
        else:
            lf_status = "قابل استفاده با محدودیت" if (al2o3 >= 10.0 and sio2 <= 20.0 and feo_mno <= 5.0) else "نامناسب/ممنوع"
            lf_score = 52 if lf_status == "قابل استفاده با محدودیت" else 30
            lf_dosage = "حداکثر ۱۰ تا ۱۵ درصد (در صورت نبود گزینه بهتر)" if lf_status == "قابل استفاده با محدودیت" else "نامناسب برای پایه سرباره سنتزی LF"
            lf_rationale = (
                f"ترکیب فعلی (Al2O3={al2o3:.1f}%، SiO2={sio2:.1f}%، B2={b2:.2f}، FeO+MnO={feo_mno:.2f}%) "
                "خارج از پنجره ایده‌آل سرباره سنتزی پیش‌ذوب‌شده پاتیل است."
            )

        lf_warning = (
            "کنترل گوگرد سرباره برگشتی (ترجیحاً زیر ۰.۵ تا ۰.۸ درصد) برای جلوگیری از اشباع و برگشت گوگرد الزامی است."
            + (f" {sulfur_note}" if sulfur_level != "مطلوب" else "")
        )
        if estimated_log_cs is not None and estimated_log_cs < -2.6 and lf_status != "نامناسب/ممنوع":
            lf_warning += f" همچنین با log Cs={estimated_log_cs:.2f}، جبران بازیسیته با آهک تازه ضروری است."

        # ---------- ۲. کوره قوس الکتریکی (EAF) ----------
        eaf_adds = ["آهک و دولومیت تازه متناسب با سیلیس و فسفر بار قراضه"]
        eaf_short_adds = ["آهک و دولومیت تازه"]
        eaf_warn_parts = [
            "پایش تجمع گوگرد در محیط اکسیدی EAF و پرهیز از چرخه بسته بدون خون‌گیری (Purge)."
        ]
        if al2o3 > 25.0:
            eaf_status = "قابل استفاده با محدودیت"
            eaf_score = 70
            eaf_dosage = "۱۰ تا ۱۵ کیلوگرم بر تن فولاد (محدودشده برای حفظ کف‌کنندگی)"
            eaf_adds.append(f"محدودیت دوز به دلیل Al2O3={al2o3:.1f}% (> ۲۵٪) جهت حفظ کف‌کنندگی سرباره (Slag Foaming)")
            eaf_short_adds.append("محدودیت دوز (کف‌کنندگی)")
            eaf_warn_parts.append(f"آلومینای بالا ({al2o3:.1f}% > ۲۵٪) کف‌کنندگی سرباره EAF را مختل می‌کند؛ دوز مصرف محدود شود.")
            eaf_rationale = "جایگزین مناسب بخشی از آهک و دولومیت، اما با قید کنترل دوز به علت Al2O3 بالای ۲۵٪."
        elif cao >= 38.0:
            eaf_status = "بسیار مناسب" if sulfur_level != "بالا" else "قابل استفاده با محدودیت"
            eaf_score = 86 if (not lf_chem_ok and sulfur_level != "بالا") else (82 if sulfur_level != "بالا" else 64)
            eaf_dosage = "۱۰ تا ۲۵ کیلوگرم بر تن فولاد (حداکثر ۲۰ تا ۳۰ درصد جایگزینی آهک)"
            if fluoride_leaching_risk == "بالا" or caf2 > 4.0:
                eaf_rationale = (
                    f"به دلیل CaF2 بالا ({caf2:.1f}%) که سرباره را برای بتن سبز و کوره بلند/سیمان رد می‌کند، "
                    "بازگشت به EAF بهترین مسیر جایگزینی آهک و بازیابی روان‌ساز است."
                )
            else:
                eaf_rationale = (
                    f"مناسب برای بازیابی CaO={cao:.1f}% و MgO={mgo:.1f}% و کاهش مصرف آهک و دولومیت تازه در EAF."
                )
        else:
            eaf_status = "قابل استفاده با محدودیت"
            eaf_score = 50
            eaf_dosage = "حداکثر ۵ تا ۱۰ کیلوگرم بر تن فولاد"
            eaf_rationale = f"به دلیل CaO پایین ({cao:.1f}%)، ارزش جایگزینی آهک در EAF محدود است."

        if sulfur_level == "بالا":
            eaf_warn_parts.append(sulfur_note)

        # ---------- ۳. کنورتر اکسیژنی (BOF / LD) ----------
        bof_adds = ["آهک و دولومیت تازه جهت تنظیم فسفرزدایی و حفاظت نسوز منیزیتی کنورتر"]
        bof_short_adds = ["آهک و دولومیت تازه"]
        if (b2 >= 2.0) and (cao >= 45.0) and (al2o3 <= 20.0) and (sulfur_level in ("مطلوب", "ثبت‌نشده")):
            bof_status = "بسیار مناسب"
            bof_score = 79 if sulfur_level == "مطلوب" else 76
            bof_dosage = "۵ تا ۱۵ کیلوگرم بر تن فولاد (جایگزین بخشی از آهک تازه)"
            bof_rationale = (
                f"بازیسیته بالا (B2={b2:.2f}، CaO={cao:.1f}%) و Al2O3 کنترل‌شده ({al2o3:.1f}% <= ۲۰٪) "
                "به تسریع تشکیل سرباره در ابتدای دمش کنورتر کمک می‌کند."
            )
        elif (b2 >= 1.7) and (al2o3 <= 25.0) and (sulfur_level != "بالا"):
            bof_status = "قابل استفاده با محدودیت"
            bof_score = 60
            bof_dosage = "۵ تا ۱۰ کیلوگرم بر تن فولاد (دوز محافظه‌کارانه)"
            bof_rationale = (
                f"قابل استفاده در ابتدای دمش کنورتر، اما به دلیل Al2O3={al2o3:.1f}% یا وضعیت مرزی گوگرد/بازیسیته نیاز به کنترل دوز دارد."
            )
        else:
            bof_status = "نامناسب/ممنوع"
            bof_score = 26
            bof_dosage = "عدم توصیه در کنورتر اکسیژنی"
            bof_rationale = (
                f"آلومینای بالا ({al2o3:.1f}%)، بازیسیته ناکافی ({b2:.2f}) یا گوگرد بالای سرباره به راندمان فسفرزدایی BOF آسیب می‌زند."
            )
        bof_warning = (
            "آلومینا یا گوگرد بالا می‌تواند به راندمان فسفرزدایی و کیفیت فولاد در BOF آسیب بزند."
            + (f" {sulfur_note}" if sulfur_level != "مطلوب" else "")
        )

        # ---------- ۴. واحد آگلومراسیون و کوره بلند (Sinter Plant / BF) ----------
        bf_adds = ["تنظیم نسبت سنگ‌آهک، دولومیت و نرمه سنگ‌آهن در مخلوط خوراک زینتر"]
        bf_short_adds = ["تنظیم خوراک زینتر"]
        if caf2 >= 1.0:
            bf_status = "نامناسب/ممنوع"
            bf_score = 10
            bf_dosage = "۰ درصد (ممنوع به دلیل CaF2 >= ۱٪)"
            bf_rationale = (
                f"مقدار CaF2 برابر {caf2:.2f}% از سقف سخت‌گیرانه ۱.۰٪ بالاتر است و باعث خوردگی شدید تجهیزات و نسوز کوره بلند می‌شود."
            )
        elif al2o3 < 20.0:
            bf_status = "بسیار مناسب"
            bf_score = 75
            bf_dosage = "۱ تا ۳ درصد مخلوط خوراک زینتر (جایگزین بخشی از سنگ‌آهک و دولومیت)"
            bf_rationale = (
                f"فلوراید بسیار پایین (CaF2={caf2:.2f}% < ۱٪) و Al2O3 کنترل‌شده ({al2o3:.1f}% < ۲۰٪)؛ "
                "گزینه مناسب جهت تامین فلاکس در واحد آگلومراسیون."
            )
        else:
            bf_status = "قابل استفاده با محدودیت"
            bf_score = 48
            bf_dosage = "حداکثر ۱ درصد مخلوط خوراک زینتر (محدودشده به علت آلومینای بالا)"
            bf_rationale = (
                f"CaF2 پایین ({caf2:.2f}%) است، اما Al2O3={al2o3:.1f}% (>= ۲۰٪) ویسکوزیته سرباره کوره بلند را افزایش می‌دهد."
            )
        bf_warning = (
            "فلوراید بالا (CaF2 >= ۱٪) باعث خوردگی شدید تجهیزات و نسوز کوره بلند می‌شود و آلومینای بالا ویسکوزیته سرباره کوره بلند را افزایش می‌دهد."
        )

        # ---------- ۵. کوره دوار سیمان (Cement Kiln - خوراک خام تولید کلینکر) ----------
        ck_adds = ["تعدیل سنگ‌آهک، خاک رس و منابع سیلیسی/آهنی در ترکیب خوراک خام کلینکر"]
        ck_short_adds = ["تعدیل خوراک خام کلینکر"]
        if caf2 >= 1.0:
            ck_status = "نامناسب/ممنوع"
            ck_score = 12
            ck_dosage = "۰ درصد (ممنوع به دلیل CaF2 >= ۱٪)"
            ck_rationale = (
                f"مقدار CaF2 برابر {caf2:.2f}% از حد سخت‌گیرانه ۱.۰٪ بالاتر است و محدودیت زیست‌محیطی و اختلال در گیرش سیمان ایجاد می‌کند."
            )
        elif mgo <= 8.0 and cao >= 40.0:
            ck_status = "بسیار مناسب"
            ck_score = 77
            ck_dosage = "۲ تا ۵ درصد خوراک خام کلینکر (متفاوت از مصرف سرد به عنوان مکمل سیمانی SCM)"
            ck_rationale = (
                f"منبع غنی CaO ({cao:.1f}%) و Al2O3 ({al2o3:.1f}%) با فلوراید زیر ۱٪ و MgO کنترل‌شده ({mgo:.1f}% <= ۸٪)؛ "
                "مناسب برای جایگزینی بخشی از خوراک خام حرارتی کوره دوار کلینکر."
            )
        elif mgo <= 10.0:
            ck_status = "قابل استفاده با محدودیت"
            ck_score = 56
            ck_dosage = "۱ تا ۲.۵ درصد خوراک خام کلینکر (وابسته به سقف مجاز MgO سیمان نهایی)"
            ck_rationale = (
                f"به دلیل MgO={mgo:.1f}% (بازه ۸ تا ۱۰٪)، فقط با نسبت اختلاط پایین در خوراک خام کلینکر قابل استفاده است."
            )
        else:
            ck_status = "قابل استفاده با محدودیت" if mgo <= 12.0 else "نامناسب/ممنوع"
            ck_score = 38 if mgo <= 12.0 else 18
            ck_dosage = "حداکثر ۱ درصد خوراک خام کلینکر" if mgo <= 12.0 else "۰ درصد (MgO بسیار بالا)"
            ck_rationale = f"مقدار بالای MgO ({mgo:.1f}%) ریسک جدی انبساط تاخیری پریکلاز در کلینکر نهایی ایجاد می‌کند."
        ck_warning = (
            "توجه: این مسیر مصرف حرارتی به عنوان خوراک خام کلینکر است (متفاوت از بتن سبز/SCM). "
            "MgO بالا خطر انبساط تاخیری در سیمان و فلوراید بالای ۱٪ محدودیت زیست‌محیطی ایجاد می‌کند."
        )

        # ---------- ۶. کوره القایی (Induction Furnace - هشدار ایمنی نسوز) ----------
        ind_status = "نامناسب/ممنوع"
        ind_score = 5
        ind_dosage = "۰ درصد در جداره اسیدی (صرفاً بررسی بسیار محدود در جداره بازی)"
        ind_adds = ["در کوره القایی با نسوز اسیدی (سیلیسی) اکیداً ممنوع؛ در نسوز بازی صرفاً دوز بسیار محدود با پایش خوردگی."]
        ind_short_adds = ["ممنوع در نسوز اسیدی"]
        ind_rationale = "نامناسب/ممنوع برای کوره‌های القایی با جداره نسوز اسیدی (سیلیسی) به دلیل واکنش شدید سرباره بازی با سیلیس."
        ind_warning = (
            "هشدار ایمنی نسوز: سرباره بازی کوره پاتیل باعث خوردگی شیمیایی شدید و سریع نسوز سیلیسی می‌شود؛ "
            "تنها در کوره‌های القایی با جداره نسوز بازی و با دوز بسیار محدود قابل بررسی است."
        )

        # ساختار ماژولار لیست ارزیابی کوره‌ها (آماده برای افزودن کوره‌های جدید در آینده)
        furnace_evaluations = [
            {
                "furnace_code": "LF",
                "furnace_name": "کوره پاتیل (LF - پایه سرباره سنتزی پیش‌ذوب‌شده)",
                "furnace_short": "کوره پاتیل (LF)",
                "status": lf_status,
                "score": lf_score,
                "dosage_limit": lf_dosage,
                "rationale": lf_rationale,
                "required_additives": lf_adds,
                "required_additives_short": " + ".join(lf_short_adds),
                "key_warning": lf_warning,
            },
            {
                "furnace_code": "EAF",
                "furnace_name": "کوره قوس الکتریکی (EAF - جایگزین بخشی از آهک و دولومیت)",
                "furnace_short": "کوره قوس (EAF)",
                "status": eaf_status,
                "score": eaf_score,
                "dosage_limit": eaf_dosage,
                "rationale": eaf_rationale,
                "required_additives": eaf_adds,
                "required_additives_short": " + ".join(eaf_short_adds),
                "key_warning": " ".join(eaf_warn_parts),
            },
            {
                "furnace_code": "BOF",
                "furnace_name": "کنورتر اکسیژنی (BOF / LD - واحدهای یکپارچه)",
                "furnace_short": "کنورتر (BOF/LD)",
                "status": bof_status,
                "score": bof_score,
                "dosage_limit": bof_dosage,
                "rationale": bof_rationale,
                "required_additives": bof_adds,
                "required_additives_short": " + ".join(bof_short_adds),
                "key_warning": bof_warning,
            },
            {
                "furnace_code": "SINTER_BF",
                "furnace_name": "واحد آگلومراسیون و کوره بلند (Sinter Plant / BF)",
                "furnace_short": "زینتر / کوره بلند (BF)",
                "status": bf_status,
                "score": bf_score,
                "dosage_limit": bf_dosage,
                "rationale": bf_rationale,
                "required_additives": bf_adds,
                "required_additives_short": " + ".join(bf_short_adds),
                "key_warning": bf_warning,
            },
            {
                "furnace_code": "CEMENT_KILN",
                "furnace_name": "کوره دوار سیمان (خوراک خام تولید کلینکر)",
                "furnace_short": "کوره دوار سیمان",
                "status": ck_status,
                "score": ck_score,
                "dosage_limit": ck_dosage,
                "rationale": ck_rationale,
                "required_additives": ck_adds,
                "required_additives_short": " + ".join(ck_short_adds),
                "key_warning": ck_warning,
            },
            {
                "furnace_code": "INDUCTION",
                "furnace_name": "کوره القایی (Induction Furnace)",
                "furnace_short": "کوره القایی",
                "status": ind_status,
                "score": ind_score,
                "dosage_limit": ind_dosage,
                "rationale": ind_rationale,
                "required_additives": ind_adds,
                "required_additives_short": " + ".join(ind_short_adds),
                "key_warning": ind_warning,
            },
        ]

        ranked_furnaces = sorted(furnace_evaluations, key=lambda x: x["score"], reverse=True)
        primary = ranked_furnaces[0]
        rejected_furnaces = [f for f in furnace_evaluations if f["status"] == "نامناسب/ممنوع"]

        return {
            "primary_recommendation": primary,
            "target_furnace_short": primary["furnace_short"],
            "target_furnace": primary["furnace_name"],
            "primary_status": primary["status"],
            "dosage_limit": primary["dosage_limit"],
            "rationale": primary["rationale"],
            "required_additives": primary["required_additives"],
            "required_additives_short": primary["required_additives_short"],
            "handling_requirement": handling_requirement,
            "handling_short": handling_short,
            "key_warning": primary["key_warning"],
            "sulfur_measured": sulfur_measured,
            "slag_sulfur_wt": round(float(slag_sulfur_wt), 3) if sulfur_measured else None,
            "sulfur_level": sulfur_level,
            "sulfur_note": sulfur_note,
            "all_furnaces": ranked_furnaces,
            "rejected_furnaces": [
                {"furnace_short": f["furnace_short"], "reason": f["rationale"]}
                for f in rejected_furnaces
            ],
        }

    # ==========================================
    # تحلیل حساسیت ویسکوزیته مؤثر با رابطه Einstein-Roscoe
    # ==========================================
    @staticmethod
    def calculate_einstein_roscoe_viscosity(
        eta_liq_pas: float,
        solid_fraction_fs: float = 0.0,
        ci_low_pas: Optional[float] = None,
        ci_high_pas: Optional[float] = None,
    ) -> dict:
        """
        تخمین حساسیت ویسکوزیته مؤثر مذاب حاوی ذرات جامد معلق با رابطه Einstein-Roscoe:
            eta_eff = eta_liq * (1 - 1.35 * fs)^(-2.5)   برای fs بین 0 تا 0.30
        """
        fs = max(0.0, min(0.30, float(solid_fraction_fs)))
        eta_liq = max(1e-4, float(eta_liq_pas))
        factor = (1.0 - 1.35 * fs) ** (-2.5)
        eta_eff = round(eta_liq * factor, 4)

        ci_low_eff = round(float(ci_low_pas) * factor, 4) if ci_low_pas is not None else None
        ci_high_eff = round(float(ci_high_pas) * factor, 4) if ci_high_pas is not None else None

        return {
            "formula": "eta_eff = eta_liq * (1 - 1.35 * fs)^(-2.5)",
            "solid_fraction_fs": round(fs, 3),
            "amplification_factor": round(factor, 3),
            "eta_liq_Pas": round(eta_liq, 4),
            "eta_eff_Pas": eta_eff,
            "eta_eff_Poise": round(eta_eff * 10.0, 2),
            "ci_low_eff_Pas": ci_low_eff,
            "ci_high_eff_Pas": ci_high_eff,
            "warning": (
                "هشدار فنی: رابطه Einstein-Roscoe صرفاً یک تحلیل حساسیت هیدرودینامیکی مرتبه اول برای ذرات جامد کروی معلق است و تغییر ترکیب شیمیایی مذاب باقی‌مانده حین تبلور را مدل نمی‌کند (برای تعادل چندفازی دقیق، محاسبات CALPHAD لازم است)."
            ),
        }

    # ==========================================
    # مدل‌های کلاسیک ویسکوزیته (Urbain & Riboud)
    # ==========================================
    @staticmethod
    def calculate_urbain_viscosity_pas(
        mole_fractions: dict[str, float], temp_k: float
    ) -> float:
        """مدل کلاسیک ویسکوزیته Urbain (1981/1987) بر اساس معادله Weymann-Frenkel (خروجی: Pa.s)."""
        t_k = max(float(temp_k), 1000.0)
        tot = sum(max(0.0, float(v)) for v in mole_fractions.values())
        if tot <= 0:
            return 0.1

        x = {k: max(0.0, float(v)) / tot for k, v in mole_fractions.items()}
        x_g = x.get("SiO2", 0.0)
        x_a = x.get("Al2O3", 0.0)
        x_m = (
            x.get("CaO", 0.0)
            + x.get("MgO", 0.0)
            + x.get("CaF2", 0.0)
            + x.get("FeO", 0.0)
            + x.get("MnO", 0.0)
        )

        alpha = x_m / (x_m + x_a) if (x_m + x_a) > 1e-9 else 0.0
        b0 = 13.8 + 39.9355 * alpha - 44.049 * (alpha ** 2)
        b1 = 30.481 - 117.1505 * alpha + 129.9978 * (alpha ** 2)
        b2 = -40.9429 + 234.0486 * alpha - 300.04 * (alpha ** 2)
        b3 = 60.7619 - 153.9276 * alpha + 211.1616 * (alpha ** 2)

        b_val = b0 + b1 * x_g + b2 * (x_g ** 2) + b3 * (x_g ** 3)
        ln_a_poise = -(0.2693 * b_val + 11.6725)

        ln_eta_poise = ln_a_poise + math.log(t_k) + (1000.0 * b_val / t_k)
        ln_eta_poise = max(-15.0, min(20.0, ln_eta_poise))
        eta_pas = math.exp(ln_eta_poise) / 10.0
        return round(max(1e-4, eta_pas), 4)

    @staticmethod
    def calculate_riboud_viscosity_pas(
        mole_fractions: dict[str, float], temp_k: float
    ) -> float:
        """مدل کلاسیک ویسکوزیته Riboud (1981) بر اساس معادله Weymann-Frenkel (خروجی: Pa.s)."""
        t_k = max(float(temp_k), 1000.0)
        tot = sum(max(0.0, float(v)) for v in mole_fractions.values())
        if tot <= 0:
            return 0.1

        x = {k: max(0.0, float(v)) / tot for k, v in mole_fractions.items()}
        x_cao_grp = (
            x.get("CaO", 0.0)
            + x.get("MgO", 0.0)
            + x.get("FeO", 0.0)
            + x.get("MnO", 0.0)
        )
        x_al2o3 = x.get("Al2O3", 0.0)
        x_caf2 = x.get("CaF2", 0.0)
        x_na2o = x.get("Na2O", 0.0) + x.get("K2O", 0.0)

        ln_a = (
            -19.81
            + 1.73 * x_cao_grp
            + 5.82 * x_caf2
            + 7.02 * x_na2o
            - 35.76 * x_al2o3
        )
        b_val = (
            31140.0
            - 23896.0 * x_cao_grp
            - 46356.0 * x_caf2
            - 39159.0 * x_na2o
            + 68833.0 * x_al2o3
        )

        ln_eta_pas = ln_a + math.log(t_k) + (b_val / t_k)
        ln_eta_pas = max(-15.0, min(20.0, ln_eta_pas))
        eta_pas = math.exp(ln_eta_pas)
        return round(max(1e-4, eta_pas), 4)

    def _fallback_viscosity_pas(self, ob: float, temp_k: float, caf2: float) -> float:
        """تخمین آرنیوسی ساده صرفاً در صورتی که فایل مدل یادگیری ماشین پیدا نشود."""
        eta = math.exp((16500.0 / temp_k) - 8.2 - (2.8 * ob) - (0.04 * caf2))
        return max(0.01, round(eta, 4))

    def _check_domain_bounds(self, feature_row: dict[str, float]) -> list[str]:
        """بررسی خروج ورودی‌ها از دامنه داده‌های آموزشی (Out-of-Distribution Guard)."""
        bounds = self.metadata.get("domain_bounds", {})
        warnings_list = []

        for feat, val in feature_row.items():
            if feat not in bounds:
                continue
            b = bounds[feat]
            if val < b["min"] or val > b["max"]:
                warnings_list.append(
                    f"مقدار {feat} ({round(val, 4)}) خارج از بازه آموزش مدل [{b['min']} تا {b['max']}] است؛ پیش‌بینی در ناحیه برون‌یابی قرار دارد."
                )
        return warnings_list

    def _raw_to_pas_poise(self, pred_raw: float) -> tuple[float, float]:
        """تبدیل خروجی خام مدل به (Pa.s, Poise) مطابق واحد دیتاست."""
        vis_median = self.metadata.get("target_stats", {}).get("median", 5.55)
        if vis_median > 1.5:
            vis_poise = max(0.005, round(float(pred_raw), 3))
            vis_pas = round(vis_poise / 10.0, 4)
        else:
            vis_pas = max(0.0005, round(float(pred_raw), 4))
            vis_poise = round(vis_pas * 10.0, 3)
        return vis_pas, vis_poise

    def _predict_viscosity(
        self, wt_comp: dict[str, float], ob_corr: float, temp_c: float, temp_k: float
    ) -> dict:
        """پیش‌بینی ویسکوزیته با مدل اصلی و محاسبه بازه اطمینان ۹۰٪ کالیبره‌شده (Conformal)."""
        if self.model is None:
            vis_pas = self._fallback_viscosity_pas(ob_corr, temp_k, wt_comp.get("CaF2", 0.0))
            return {
                "vis_pas": vis_pas,
                "vis_poise": round(vis_pas * 10.0, 2),
                "ci_low_pas": None,
                "ci_high_pas": None,
                "ci_low_poise": None,
                "ci_high_poise": None,
                "model_name": "Empirical Fallback",
                "ood_warnings": [],
            }

        feature_cols = self.metadata.get(
            "feature_columns",
            ["Temperature", "OB", "CaO", "Al2O3", "SiO2", "CaF2", "MgO"],
        )
        oxide_features = [c for c in feature_cols if c not in ("Temperature", "OB")]

        temp_unit = self.metadata.get("detected_temp_unit", "K")
        model_temp = temp_k if temp_unit == "K" else temp_c

        comp_unit = self.metadata.get("detected_comp_unit", "mole_or_mass_fraction")
        if comp_unit == "mole_or_mass_fraction":
            model_comp = self.wt_to_mole_fractions(wt_comp, subset=oxide_features)
        else:
            model_comp = {c: float(wt_comp.get(c, 0.0)) for c in oxide_features}

        row = {}
        for col in feature_cols:
            if col == "Temperature":
                row[col] = float(model_temp)
            elif col == "OB":
                row[col] = float(ob_corr)
            else:
                row[col] = float(model_comp.get(col, 0.0))

        ood_warnings = self._check_domain_bounds(row)
        X_input = pd.DataFrame([row], columns=feature_cols)

        pred_raw = max(1e-6, float(self.model.predict(X_input)[0]))
        vis_pas, vis_poise = self._raw_to_pas_poise(pred_raw)

        ci_low_pas = ci_high_pas = ci_low_poise = ci_high_poise = None
        uq_meta = self.metadata.get("uncertainty_quantification", {})
        conformal_q_ln = uq_meta.get("conformal_q_ln")

        if isinstance(conformal_q_ln, (int, float)) and conformal_q_ln > 0:
            raw_low = pred_raw * math.exp(-float(conformal_q_ln))
            raw_high = pred_raw * math.exp(float(conformal_q_ln))
            ci_low_pas, ci_low_poise = self._raw_to_pas_poise(raw_low)
            ci_high_pas, ci_high_poise = self._raw_to_pas_poise(raw_high)
        elif self.q05_model is not None and self.q95_model is not None:
            try:
                raw_low = float(self.q05_model.predict(X_input)[0])
                raw_high = float(self.q95_model.predict(X_input)[0])
                low_pas, low_poise = self._raw_to_pas_poise(raw_low)
                high_pas, high_poise = self._raw_to_pas_poise(raw_high)
                ci_low_pas = round(min(low_pas, vis_pas), 4)
                ci_high_pas = round(max(high_pas, vis_pas), 4)
                ci_low_poise = round(min(low_poise, vis_poise), 3)
                ci_high_poise = round(max(high_poise, vis_poise), 3)
            except Exception:
                ci_low_pas = ci_high_pas = ci_low_poise = ci_high_poise = None

        model_name = self.metadata.get("best_model_name", "Gradient Boosting")
        return {
            "vis_pas": vis_pas,
            "vis_poise": vis_poise,
            "ci_low_pas": ci_low_pas,
            "ci_high_pas": ci_high_pas,
            "ci_low_poise": ci_low_poise,
            "ci_high_poise": ci_high_poise,
            "model_name": model_name,
            "ood_warnings": ood_warnings,
        }

    def _assess_dusting_risk(self, b2: float, al2o3: float, mgo: float) -> tuple[str, str]:
        """ارزیابی ریسک پودرشوندگی سرباره حین سرد شدن (تبدیل فاز beta-C2S به gamma-C2S)."""
        if 1.7 <= b2 <= 2.6 and al2o3 < 15.0 and mgo < 10.0:
            return (
                "بالا (High)",
                "نسبت CaO/SiO2 نزدیک به استوکیومتری C2S است؛ در سرد شدن آهسته ریسک شدید پودرشوندگی (تبدیل β به γ-C2S با ~۱۲٪ انبساط حجمی) وجود دارد.",
            )
        if b2 > 2.6:
            return (
                "متوسط تا بالا (Medium-High)",
                "به دلیل CaO بالا، علاوه بر احتمال تشکیل C2S، ریسک وجود آهک آزاد (f-CaO) و انبساط هیدراسیونی در کاربردهای ساختمانی وجود دارد.",
            )
        return (
            "پایین تا کنترل‌پذیر (Low-Moderate)",
            "ترکیب خارج از ناحیه بحرانی پودرشوندگی مستقیم C2S است، اما آزمون پایداری حجمی پیش از مصرف در بتن/راه‌سازی توصیه می‌شود.",
        )

    def evaluate_slag(
        self,
        CaO: float,
        Al2O3: float,
        SiO2: float,
        CaF2: float = 0.0,
        MgO: float = 0.0,
        FeO: float = 0.0,
        MnO: float = 0.0,
        temperature: float = 1600.0,
        a_O: float = 0.0005,
        slag_ratio_kg_per_ton: float = 15.0,
        initial_s_ppm: float = 250.0,
        melt_weight_ton: float = 100.0,
        solid_fraction_fs: float = 0.0,
        slag_sulfur_wt: Optional[float] = None,
    ) -> dict:
        """ارزیابی جامع متالورژیکی، پیش‌بینی ویسکوزیته (ML + Conformal + کلاسیک)، ΔS، بتن سبز، چندکوره‌ای و Einstein-Roscoe."""
        raw_comp = {
            "CaO": CaO,
            "Al2O3": Al2O3,
            "SiO2": SiO2,
            "MgO": MgO,
            "CaF2": CaF2,
            "FeO": FeO,
            "MnO": MnO,
        }
        wt = self.normalize_composition(raw_comp)

        temp_c = float(temperature)
        temp_k = round(temp_c + 273.15, 2)

        ob_std, ob_corr, mole_fractions = self.calculate_optical_basicity(wt)
        log_cs = self.calculate_log_sulfide_capacity(ob_std, temp_k)

        sio2_safe = max(wt["SiO2"], 0.1)
        al2o3_safe = max(wt["Al2O3"], 0.1)

        b2 = round(wt["CaO"] / sio2_safe, 2)
        b3 = round((wt["CaO"] + wt["MgO"]) / max(wt["SiO2"] + wt["Al2O3"], 0.1), 2)
        cao_al2o3 = round(wt["CaO"] / al2o3_safe, 2)
        mannesmann = round(wt["CaO"] / (sio2_safe * al2o3_safe), 3)
        feo_mno = round(wt["FeO"] + wt["MnO"], 2)

        vis_info = self._predict_viscosity(wt, ob_corr, temp_c, temp_k)
        vis_pas = vis_info["vis_pas"]
        vis_poise = vis_info["vis_poise"]
        model_used = vis_info["model_name"]
        ood_warnings = vis_info["ood_warnings"]

        urbain_pas = self.calculate_urbain_viscosity_pas(mole_fractions, temp_k)
        riboud_pas = self.calculate_riboud_viscosity_pas(mole_fractions, temp_k)

        desulf_info = self.estimate_desulfurization(
            log_cs=log_cs,
            temp_k=temp_k,
            a_O=a_O,
            slag_ratio_kg_per_ton=slag_ratio_kg_per_ton,
            initial_s_ppm=initial_s_ppm,
            melt_weight_ton=melt_weight_ton,
        )
        green_concrete = self.evaluate_green_concrete_screening(wt)
        einstein_roscoe = self.calculate_einstein_roscoe_viscosity(
            eta_liq_pas=vis_pas,
            solid_fraction_fs=solid_fraction_fs,
            ci_low_pas=vis_info["ci_low_pas"],
            ci_high_pas=vis_info["ci_high_pas"],
        )

        refining_notes = []

        if vis_pas < 0.04:
            refining_notes.append(
                "ویسکوزیته بسیار پایین است؛ اگرچه سینتیک انتقال جرم سریع است، اما ریسک خوردگی شیمیایی نسوز پاتیل و گیراندازی سرباره در مذاب افزایش می‌یابد."
            )
        elif 0.04 <= vis_pas <= 0.35:
            refining_notes.append(
                "ویسکوزیته در بازه مطلوب سیالیت و انتقال جرم برای عملیات تصفیه در کوره پاتیل قرار دارد."
            )
        else:
            refining_notes.append(
                "ویسکوزیته نسبتاً بالا است که می‌تواند سینتیک گوگردزدایی و جذب آخال‌های غیرفلزی را کند کند؛ اصلاح ترکیب (تنظیم نسبت CaO/Al2O3 یا افزودن کنترل‌شده CaF2) یا افزایش دما بررسی شود."
            )

        if log_cs >= -2.1:
            refining_notes.append(
                f"ظرفیت گوگردزدایی (log Cs = {log_cs}) مطلوب است و پتانسیل بالایی برای جذب گوگرد از مذاب دارد."
            )
        else:
            refining_notes.append(
                f"ظرفیت گوگردزدایی (log Cs = {log_cs}) نسبتاً پایین است؛ افزایش بازیسیته نوری (افزودن CaO) و کاهش SiO2 به بهبود آن کمک می‌کند."
            )

        if 0.20 <= mannesmann <= 0.35:
            refining_notes.append(
                f"شاخص مانسمان ({mannesmann}) در پنجره بهینه گوگردزدایی و جذب آخال قرار دارد."
            )
        elif mannesmann < 0.20:
            refining_notes.append(
                f"شاخص مانسمان ({mannesmann}) پایین‌تر از بازه بهینه (0.20–0.35) است که نشان‌دهنده نسبت زیاد SiO2/Al2O3 به CaO می‌باشد."
            )
        else:
            refining_notes.append(
                f"شاخص مانسمان ({mannesmann}) بالاتر از 0.35 است؛ احتمال اشباع آهک (رسوب فاز جامد CaO) و افت سیالیت موضعی بررسی شود."
            )

        if wt["MgO"] < 6.0:
            refining_notes.append(
                f"مقدار MgO ({wt['MgO']}%) کمتر از آستانه ایمن (~۶ تا ۸٪) است؛ احتمال سایش شیمیایی نسوز منیزیت-کربنی پاتیل وجود دارد."
            )
        elif wt["MgO"] > 12.0:
            refining_notes.append(
                f"مقدار MgO ({wt['MgO']}%) بالا است و می‌تواند باعث تشکیل فازهای جامد پریکلاز و افزایش ویسکوزیته ظاهری شود."
            )

        if feo_mno > 2.5:
            refining_notes.append(
                f"مجموع FeO + MnO برابر {feo_mno}% است (بالاتر از حد ایده‌آل < ۲٪ در پاتیل)؛ ریسک اکسیداسیون مجدد مذاب و افت راندمان گوگردزدایی وجود دارد."
            )

        if wt["CaF2"] > 6.0:
            refining_notes.append(
                f"مصرف CaF2 ({wt['CaF2']}%) بالا است؛ به دلیل خوردگی نسوز و محدودیت‌های زیست‌محیطی (شستشوی فلوراید در بازیافت)، جایگزینی بخشی از آن با تنظیم نسبت CaO/Al2O3 توصیه می‌شود."
            )

        dusting_level, dusting_detail = self._assess_dusting_risk(b2, wt["Al2O3"], wt["MgO"])
        furnace_recycling = self.recommend_furnace_recycling(
            wt=wt,
            dusting_risk_level=dusting_level,
            fluoride_leaching_risk=green_concrete["fluoride_leaching_risk"],
            estimated_log_cs=log_cs,
            slag_sulfur_wt=slag_sulfur_wt,
        )

        recycling_recs = []

        if feo_mno <= 2.5 and wt["CaO"] >= 45.0:
            recycling_recs.append(
                "بازگشت کنترل‌شده به چرخه فولادسازی (بازیافت داخلی به‌عنوان جایگزین بخشی از آهک و سرباره‌ساز در EAF یا پاتیل بعدی) با صرفه‌جویی در مصرف آهک تازه."
            )

        if wt["CaO"] >= 40.0 and wt["Al2O3"] >= 15.0:
            recycling_recs.append(
                "استفاده به‌عنوان ماده مکمل سیمانی / فعال‌کننده قلیایی در بتن سبز و ملات‌های خودترمیم‌شونده (به شرط آسیاب‌کردن، کنترل فاز آمورف و آزمون انبساط حجمی)."
            )

        if wt["CaF2"] <= 3.0:
            recycling_recs.append(
                "استفاده در زیرساس راه‌سازی یا مصالح ساختمانی پس از هوازدگی (Aging)، سردسازی سریع (گرانوله‌کردن) یا تثبیت شیمیایی برای مهار آهک آزاد."
            )
        else:
            recycling_recs.append(
                "به دلیل حضور CaF2 نسبتاً بالا، پیش از مصرف در راه‌سازی یا پروژه‌های عمرانی، انجام آزمون شستشوی فلوراید (Leaching Test) الزامی است."
            )

        recycling_recs.append(f"وضعیت پایداری سرد شدن و پودرشوندگی ({dusting_level}): {dusting_detail}")

        return {
            "model_used": model_used,
            "temperature_C": temp_c,
            "temperature_K": temp_k,
            "weight_percent": wt,
            "mole_fraction": mole_fractions,
            "optical_basicity": ob_std,
            "optical_basicity_corrected": ob_corr,
            "basicity_CaO_SiO2": b2,
            "basicity_B3": b3,
            "CaO_Al2O3_ratio": cao_al2o3,
            "mannesmann_index": mannesmann,
            "FeO_plus_MnO": feo_mno,
            "predicted_viscosity_Pas": vis_pas,
            "predicted_viscosity_Poise": vis_poise,
            "viscosity_ci_low_Pas": vis_info["ci_low_pas"],
            "viscosity_ci_high_Pas": vis_info["ci_high_pas"],
            "viscosity_ci_low_Poise": vis_info["ci_low_poise"],
            "viscosity_ci_high_Poise": vis_info["ci_high_poise"],
            "urbain_viscosity_Pas": urbain_pas,
            "riboud_viscosity_Pas": riboud_pas,
            "estimated_log_Cs": log_cs,
            "desulfurization": desulf_info,
            "green_concrete_screening": green_concrete,
            "furnace_recycling": furnace_recycling,
            "einstein_roscoe": einstein_roscoe,
            "dusting_risk_level": dusting_level,
            "in_domain": len(ood_warnings) == 0,
            "ood_warnings": ood_warnings,
            "refining_assessment": refining_notes,
            "recycling_recommendations": recycling_recs,
        }

    def simulate_additive(
        self,
        base_comp: dict[str, float],
        temperature: float,
        additive_oxide: str,
        max_kg_per_100kg: float = 15.0,
        steps: int = 7,
    ) -> list[dict]:
        """شبیه‌سازی موازنه جرم افزودن یک اکسید به ازای ۱۰۰ کیلوگرم سرباره پایه."""
        norm_base = self.normalize_composition(base_comp)
        if additive_oxide not in norm_base:
            raise ValueError(f"افزودنی '{additive_oxide}' در لیست اکسیدهای مجاز نیست.")

        step_size = max_kg_per_100kg / max(1, steps - 1)
        results = []

        for i in range(steps):
            added_kg = round(i * step_size, 2)
            new_mass = {k: v for k, v in norm_base.items()}
            new_mass[additive_oxide] += added_kg

            res = self.evaluate_slag(
                CaO=new_mass.get("CaO", 0.0),
                Al2O3=new_mass.get("Al2O3", 0.0),
                SiO2=new_mass.get("SiO2", 0.0),
                CaF2=new_mass.get("CaF2", 0.0),
                MgO=new_mass.get("MgO", 0.0),
                FeO=new_mass.get("FeO", 0.0),
                MnO=new_mass.get("MnO", 0.0),
                temperature=temperature,
            )

            results.append(
                {
                    "Added_kg_per_100kg": added_kg,
                    f"{additive_oxide}_wt%": res["weight_percent"][additive_oxide],
                    "Optical_Basicity": res["optical_basicity"],
                    "OB_Corrected": res["optical_basicity_corrected"],
                    "Viscosity_Pas": res["predicted_viscosity_Pas"],
                    "log_Cs": res["estimated_log_Cs"],
                    "Mannesmann_Index": res["mannesmann_index"],
                    "In_Domain": res["in_domain"],
                }
            )
        return results

    # ==========================================
    # موتور بهینه‌سازی معکوس اقتصادی (Inverse Design)
    # ==========================================
    def _batch_evaluate_candidates(
        self,
        base_wt: dict[str, float],
        add_matrix: np.ndarray,
        temp_c: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ارزیابی برداری و سریع یک دسته از نسخه‌های شارژ افزودنی (N x 5)."""
        n_cand = add_matrix.shape[0]
        base_vec = np.array([float(base_wt.get(ox, 0.0)) for ox in self.OXIDE_ORDER], dtype=float)
        mass_mat = np.tile(base_vec, (n_cand, 1))

        idx_map = {ox: self.OXIDE_ORDER.index(ox) for ox in self.ADDITIVE_OXIDES}
        for j, ox in enumerate(self.ADDITIVE_OXIDES):
            mass_mat[:, idx_map[ox]] += np.maximum(0.0, add_matrix[:, j])

        wt_mat = (mass_mat / np.maximum(mass_mat.sum(axis=1, keepdims=True), 1e-9)) * 100.0

        molar_masses = np.array([self.OXIDE_PROPERTIES[ox]["molar_mass"] for ox in self.OXIDE_ORDER])
        n_anions = np.array([self.OXIDE_PROPERTIES[ox]["n_anion"] for ox in self.OXIDE_ORDER])
        lambdas = np.array([self.OXIDE_PROPERTIES[ox]["lambda"] for ox in self.OXIDE_ORDER])

        moles_mat = wt_mat / molar_masses
        mole_frac_mat = moles_mat / np.maximum(moles_mat.sum(axis=1, keepdims=True), 1e-9)

        eq_std = mole_frac_mat * n_anions
        ob_std = (eq_std * lambdas).sum(axis=1) / np.maximum(eq_std.sum(axis=1), 1e-9)

        x_corr = mole_frac_mat.copy()
        i_cao = self.OXIDE_ORDER.index("CaO")
        i_al = self.OXIDE_ORDER.index("Al2O3")
        i_mg = self.OXIDE_ORDER.index("MgO")

        charge_need = x_corr[:, i_al]
        used_cao = np.minimum(x_corr[:, i_cao], charge_need)
        x_corr[:, i_cao] -= used_cao
        rem_need = charge_need - used_cao
        used_mgo = np.minimum(x_corr[:, i_mg], rem_need)
        x_corr[:, i_mg] -= used_mgo

        eq_corr = x_corr * n_anions
        ob_corr = (eq_corr * lambdas).sum(axis=1) / np.maximum(eq_corr.sum(axis=1), 1e-9)

        temp_k = temp_c + 273.15
        log_cs = ((22690.0 - 54640.0 * ob_std) / temp_k) + (43.6 * ob_std) - 25.2

        ood_count = np.zeros(n_cand, dtype=float)
        if self.model is None:
            i_caf2 = self.OXIDE_ORDER.index("CaF2")
            vis_pas = np.maximum(
                0.01, np.exp((16500.0 / temp_k) - 8.2 - (2.8 * ob_corr) - (0.04 * wt_mat[:, i_caf2]))
            )
            return wt_mat, vis_pas, log_cs, ood_count

        feature_cols = self.metadata.get(
            "feature_columns",
            ["Temperature", "OB", "CaO", "Al2O3", "SiO2", "CaF2", "MgO"],
        )
        oxide_features = [c for c in feature_cols if c not in ("Temperature", "OB")]
        temp_unit = self.metadata.get("detected_temp_unit", "K")
        model_temp = temp_k if temp_unit == "K" else temp_c
        comp_unit = self.metadata.get("detected_comp_unit", "mole_or_mass_fraction")

        if comp_unit == "mole_or_mass_fraction":
            sub_idx = [self.OXIDE_ORDER.index(ox) for ox in oxide_features]
            sub_moles = moles_mat[:, sub_idx]
            sub_frac = sub_moles / np.maximum(sub_moles.sum(axis=1, keepdims=True), 1e-9)
            comp_dict = {ox: sub_frac[:, k] for k, ox in enumerate(oxide_features)}
        else:
            comp_dict = {ox: wt_mat[:, self.OXIDE_ORDER.index(ox)] for ox in oxide_features}

        feat_data = {}
        bounds = self.metadata.get("domain_bounds", {})
        for col in feature_cols:
            if col == "Temperature":
                arr = np.full(n_cand, float(model_temp))
            elif col == "OB":
                arr = ob_corr
            else:
                arr = comp_dict[col]
            feat_data[col] = arr
            if col in bounds:
                b = bounds[col]
                ood_count += ((arr < b["min"]) | (arr > b["max"])).astype(float)

        X_df = pd.DataFrame(feat_data, columns=feature_cols)
        preds_raw = np.asarray(self.model.predict(X_df), dtype=float)

        vis_median = self.metadata.get("target_stats", {}).get("median", 5.55)
        if vis_median > 1.5:
            vis_pas = np.maximum(0.002, preds_raw / 10.0)
        else:
            vis_pas = np.maximum(0.002, preds_raw)

        return wt_mat, vis_pas, log_cs, ood_count

    def optimize_additive_charge(
        self,
        base_comp: dict[str, float],
        temperature: float,
        target_vis_min: float = 0.06,
        target_vis_max: float = 0.22,
        min_log_cs: float = -2.10,
        max_caf2_wt: float = 5.0,
        min_mgo_wt: float = 6.0,
        max_mgo_wt: float = 11.5,
        max_total_added_kg: float = 20.0,
        unit_prices: Optional[dict[str, float]] = None,
        caf2_env_penalty_per_kg: float = 0.50,
        max_bounds: Optional[dict[str, float]] = None,
        fast_mode: bool = False,
    ) -> dict:
        """
        بهینه‌سازی معکوس (Inverse Design) با الگوریتم تکامل تفاضلی (Differential Evolution).
        """
        norm_base = self.normalize_composition(base_comp)
        prices_map = dict(self.DEFAULT_ADDITIVE_PRICES_USD_KG)
        if unit_prices:
            prices_map.update(unit_prices)
        price_vec = np.array([float(prices_map[ox]) for ox in self.ADDITIVE_OXIDES], dtype=float)

        max_tot = max(1.0, float(max_total_added_kg))
        default_bounds = {
            "CaO": max_tot,
            "Al2O3": min(max_tot, 18.0),
            "CaF2": min(max_tot, 6.0),
            "MgO": min(max_tot, 12.0),
            "SiO2": min(max_tot, 15.0),
        }
        if max_bounds:
            default_bounds.update(max_bounds)
        bounds = [(0.0, max(0.0, float(default_bounds[ox]))) for ox in self.ADDITIVE_OXIDES]

        i_caf2 = self.OXIDE_ORDER.index("CaF2")
        i_mgo = self.OXIDE_ORDER.index("MgO")
        idx_caf2_add = self.ADDITIVE_OXIDES.index("CaF2")

        def objective(x: np.ndarray) -> np.ndarray | float:
            is_1d = x.ndim == 1
            add_mat = x.reshape(1, -1) if is_1d else x.T

            wt_mat, vis_pas, log_cs, ood_count = self._batch_evaluate_candidates(
                norm_base, add_mat, float(temperature)
            )

            mat_cost = (add_mat * price_vec).sum(axis=1)
            env_pen = add_mat[:, idx_caf2_add] * float(caf2_env_penalty_per_kg)

            v_low = np.maximum(0.0, float(target_vis_min) - vis_pas)
            v_high = np.maximum(0.0, vis_pas - float(target_vis_max))
            cs_viol = np.maximum(0.0, float(min_log_cs) - log_cs)
            caf2_viol = np.maximum(0.0, wt_mat[:, i_caf2] - float(max_caf2_wt))
            mgo_low = np.maximum(0.0, float(min_mgo_wt) - wt_mat[:, i_mgo])
            mgo_high = np.maximum(0.0, wt_mat[:, i_mgo] - float(max_mgo_wt))
            tot_viol = np.maximum(0.0, add_mat.sum(axis=1) - float(max_total_added_kg))

            penalty = (
                8000.0 * (v_low ** 2 + v_high ** 2)
                + 800.0 * (v_low + v_high)
                + 2500.0 * (cs_viol ** 2)
                + 350.0 * cs_viol
                + 150.0 * (caf2_viol ** 2)
                + 45.0 * caf2_viol
                + 80.0 * (mgo_low ** 2 + mgo_high ** 2)
                + 25.0 * (mgo_low + mgo_high)
                + 100.0 * (tot_viol ** 2)
                + 40.0 * tot_viol
                + 400.0 * ood_count
            )

            total_obj = mat_cost + env_pen + penalty
            return float(total_obj[0]) if is_1d else total_obj

        zero_vec = np.zeros(len(self.ADDITIVE_OXIDES), dtype=float)
        zero_score = float(objective(zero_vec))

        n_iter = 28 if fast_mode else 45
        pop_sz = 9 if fast_mode else 12

        try:
            res = differential_evolution(
                objective,
                bounds=bounds,
                seed=42,
                maxiter=n_iter,
                popsize=pop_sz,
                tol=1e-3,
                polish=False,
                updating="deferred",
                vectorized=True,
                workers=1,
            )
            best_x = np.asarray(res.x, dtype=float)
            best_score = float(res.fun)
        except Exception:
            res = differential_evolution(
                lambda x: float(objective(np.asarray(x, dtype=float))),
                bounds=bounds,
                seed=42,
                maxiter=24,
                popsize=8,
                tol=1e-3,
                polish=False,
            )
            best_x = np.asarray(res.x, dtype=float)
            best_score = float(res.fun)

        if zero_score <= best_score:
            best_x = zero_vec

        snapped_x = np.where(best_x < 0.15, 0.0, np.round(best_x, 2))
        if float(objective(snapped_x)) <= float(objective(best_x)) + 0.5:
            best_x = snapped_x
        else:
            best_x = np.round(best_x, 2)

        recommended_additives = {
            ox: float(best_x[j]) for j, ox in enumerate(self.ADDITIVE_OXIDES)
        }

        base_eval = self.evaluate_slag(
            CaO=norm_base.get("CaO", 0.0),
            Al2O3=norm_base.get("Al2O3", 0.0),
            SiO2=norm_base.get("SiO2", 0.0),
            CaF2=norm_base.get("CaF2", 0.0),
            MgO=norm_base.get("MgO", 0.0),
            FeO=norm_base.get("FeO", 0.0),
            MnO=norm_base.get("MnO", 0.0),
            temperature=float(temperature),
        )

        new_mass = dict(norm_base)
        for ox, kg in recommended_additives.items():
            new_mass[ox] = new_mass.get(ox, 0.0) + kg

        opt_eval = self.evaluate_slag(
            CaO=new_mass.get("CaO", 0.0),
            Al2O3=new_mass.get("Al2O3", 0.0),
            SiO2=new_mass.get("SiO2", 0.0),
            CaF2=new_mass.get("CaF2", 0.0),
            MgO=new_mass.get("MgO", 0.0),
            FeO=new_mass.get("FeO", 0.0),
            MnO=new_mass.get("MnO", 0.0),
            temperature=float(temperature),
        )

        unmet_constraints = []
        vis_opt = opt_eval["predicted_viscosity_Pas"]
        cs_opt = opt_eval["estimated_log_Cs"]
        wp_opt = opt_eval["weight_percent"]

        if not (target_vis_min <= vis_opt <= target_vis_max):
            unmet_constraints.append(
                f"ویسکوزیته نهایی ({vis_opt:.4f} Pa.s) کمی خارج از بازه هدف [{target_vis_min:.2f}, {target_vis_max:.2f}] است."
            )
        if cs_opt < min_log_cs:
            unmet_constraints.append(
                f"ظرفیت گوگردزدایی نهایی ({cs_opt:.3f}) پایین‌تر از حد هدف ({min_log_cs:.2f}) است."
            )
        if wp_opt["CaF2"] > max_caf2_wt + 0.05:
            unmet_constraints.append(
                f"درصد CaF2 نهایی ({wp_opt['CaF2']:.2f}%) از سقف مجاز ({max_caf2_wt:.1f}%) بیشتر شده است."
            )
        if not (min_mgo_wt - 0.1 <= wp_opt["MgO"] <= max_mgo_wt + 0.1):
            unmet_constraints.append(
                f"درصد MgO نهایی ({wp_opt['MgO']:.2f}%) خارج از بازه حفاظت نسوز [{min_mgo_wt:.1f}%, {max_mgo_wt:.1f}%] است."
            )
        if not opt_eval["in_domain"]:
            unmet_constraints.append("ترکیب نهایی در بخشی از ویژگی‌ها خارج از دامنه آموزش مدل (OOD) قرار گرفته است.")

        cost_breakdown = {}
        total_material_cost = 0.0
        for ox, kg in recommended_additives.items():
            c_usd = round(kg * float(prices_map[ox]), 3)
            cost_breakdown[ox] = c_usd
            total_material_cost += c_usd

        env_penalty_usd = round(
            recommended_additives["CaF2"] * float(caf2_env_penalty_per_kg), 3
        )

        return {
            "feasible": len(unmet_constraints) == 0,
            "unmet_constraints": unmet_constraints,
            "recommended_additives_kg_per_100kg": recommended_additives,
            "total_added_kg_per_100kg": round(sum(recommended_additives.values()), 2),
            "cost_breakdown_usd_per_100kg": cost_breakdown,
            "material_cost_usd_per_100kg": round(total_material_cost, 3),
            "material_cost_usd_per_ton_slag": round(total_material_cost * 10.0, 2),
            "caf2_env_penalty_usd_per_100kg": env_penalty_usd,
            "base_evaluation": base_eval,
            "optimized_evaluation": opt_eval,
        }


if __name__ == "__main__":
    engine = LadleSlagMetallurgyEngine()
    sample = engine.evaluate_slag(
        CaO=52.0, Al2O3=18.0, SiO2=14.0, MgO=8.0, CaF2=3.0, FeO=1.5, MnO=0.5, temperature=1600.0,
        solid_fraction_fs=0.10, slag_sulfur_wt=None,
    )
    fr = sample["furnace_recycling"]
    print("=" * 72)
    print("METALLURGY ENGINE SELF-TEST (MULTI-FURNACE ROUTER)")
    print(f"ML Viscosity    : {sample['predicted_viscosity_Pas']} Pa.s | 90% CI: [{sample['viscosity_ci_low_Pas']}, {sample['viscosity_ci_high_Pas']}]")
    print(f"Einstein-Roscoe : fs={sample['einstein_roscoe']['solid_fraction_fs']} -> eta_eff={sample['einstein_roscoe']['eta_eff_Pas']} Pa.s")
    print(f"Desulfurization : Ls={sample['desulfurization']['Ls']} | S_final={sample['desulfurization']['final_s_ppm']} ppm | Removed={sample['desulfurization']['removed_s_kg']} kg")
    print(f"Green Concrete  : HM={sample['green_concrete_screening']['hydraulic_modulus']} | Self-Healing={sample['green_concrete_screening']['self_healing_score']}% | Fluoride Risk={sample['green_concrete_screening']['fluoride_leaching_risk']}")
    print(f"Primary Furnace : {fr['target_furnace_short']} ({fr['primary_status']}) | Limit: {fr['dosage_limit']}")
    print(f"Handling        : {fr['handling_short']}")
    print(f"All 6 Furnaces  : {[ (f['furnace_code'], f['status'], f['score']) for f in fr['all_furnaces'] ]}")
    print("=" * 72)
    _kin_base = engine.evaluate_slag(
        CaO=52.0, Al2O3=18.0, SiO2=14.0, MgO=8.0, CaF2=3.0, FeO=1.5, MnO=0.5, temperature=1600.0
    )
    kin = engine.simulate_desulfurization_kinetics(
        predicted_viscosity_Pas=_kin_base["predicted_viscosity_Pas"],
        log_Cs=_kin_base["estimated_log_Cs"],
        temperature_C=1600.0,
        argon_flow_NL_min=400.0,
        bath_depth_m=2.8,
        refining_time_min=20.0,
    )
    print(
        f"KINETICS SELF-TEST (Q=400 NL/min, t=20 min) | eps={kin['stirring_power_W_ton']} W/ton | "
        f"k_app={kin['k_apparent_per_min']}/min | SlagRes={kin['slag_resistance_pct']}% | "
        f"S(20m)={kin['S_at_time_ppm']} ppm (Eq:{kin['S_equilibrium_ppm']}) | "
        f"Approach={kin['approach_to_equilibrium_pct']}% | Rem={kin['removed_S_kinetic_kg']} kg"
    )