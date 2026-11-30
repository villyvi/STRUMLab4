import asyncio
import getpass
import json
import os
from pyodide.http import pyfetch


def get_gemini_key(api_key: str | None = None) -> str:

    if api_key and api_key.strip():
        return api_key.strip()

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    entered = getpass.getpass("Введіть Gemini API key (ключ не зберігається в коді): ").strip()
    if entered:
        os.environ["GEMINI_API_KEY"] = entered
    return entered


async def ask_gemini(
    prompt: str,
    context_data: str = "",
    api_key: str | None = None,
    model: str = "gemini-3.8-flash",
    retries: int = 3,
) -> str:
    key = get_gemini_key(api_key)
    if not key:
        return "API-ключ не введено — аналітичний коментар від LLM пропущено (локальні розрахунки pandas працюють без ключа)."

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "x-goog-api-key": key,
        "Content-Type": "application/json",
    }
    full_prompt = f"{prompt}\n\nДані:\n{context_data}" if context_data else prompt
    payload = {
        "system_instruction": {
            "parts": [
                {
                    "text": (
                        "Ти — продуктовий data-аналітик. Спирайся ЛИШЕ на передані дані та цифри, "
                        "не вигадуй нових метрик і відповідай українською."
                    )
                }
            ]
        },
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }

    for attempt in range(1, retries + 1):
        resp = await pyfetch(url, method="POST", headers=headers, body=json.dumps(payload))
        data = await resp.json()

        if resp.status == 200:
            candidates = data.get("candidates", [])
            if not candidates:
                return f"Порожня відповідь від Gemini: {data}"
            parts = candidates[0].get("content", {}).get("parts", [])
            return "\n".join(p.get("text", "") for p in parts if "text" in p).strip()

        if resp.status == 503 and attempt < retries:
            await asyncio.sleep(2 * attempt)
            continue

        return f"Помилка Gemini API ({resp.status}): {data}"

import pandas as pd

events_df = pd.read_csv("events.csv")
users_df = pd.read_csv("users.csv")

print("events_df:", events_df.shape)
print("users_df:", users_df.shape)

import numpy as np
import pandas as pd

events_df = pd.read_csv("events.csv")
users_df = pd.read_csv("users.csv")

print("events_df:", events_df.shape)
print("users_df:", users_df.shape)

if "events_df" not in globals() or "users_df" not in globals():
    raise RuntimeError("Спочатку завантаж events_df та users_df.")

merged_df = events_df.merge(users_df, on="user_id", how="left")


# 1. Автоматичний EDA
def auto_eda(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "Датасет порожній."

    missing = df.isna().sum()
    missing_info = {col: int(cnt) for col, cnt in missing.items() if cnt > 0}
    dups = int(df.duplicated().sum())

    lines = [
        f"Автоматичний EDA ({df.shape[0]} рядків, {df.shape[1]} колонок)\n",
        f"- Дублікатів рядків: {dups}",
        f"- Пропуски: {missing_info if missing_info else 'відсутні'}",
        "- Типи колонок: " + ", ".join([f"`{c}` ({t})" for c, t in df.dtypes.items()]),
    ]

    for col in df.select_dtypes(include=["object", "category", "string"]).columns:
        uniq = df[col].nunique(dropna=True)
        top = df[col].astype(str).value_counts(dropna=False).head(3).to_dict()
        lines.append(f"- `{col}`: унікальних значень — {uniq}, топ-3 — `{top}`")

    return "\n".join(lines)


# 2. Аналіз відхилень/аномалій по сегментах
def analyze_segments(df: pd.DataFrame, group_col: str) -> str:
    if group_col not in df.columns:
        return f"Колонки `{group_col}` немає в таблиці. Доступні: {list(df.columns)}"

    vc = df[group_col].astype(str).value_counts(dropna=False)
    total = len(df)
    avg_share = 100 / max(len(vc), 1)

    lines = [f"Розподіл і відхилення за `{group_col}` (середня частка ~{avg_share:.1f}%)"]
    for val, cnt in vc.head(10).items():
        share = cnt / total * 100
        flag = " — помітний перекос вгору" if share > avg_share * 1.5 else (
            " — дуже низька частка" if share < avg_share * 0.3 else ""
        )
        lines.append(f"- {val}: {cnt} ({share:.2f}%){flag}")

    return "\n".join(lines)


# 3. Генерація гіпотез на основі реальних чисел
def generate_hypotheses(events: pd.DataFrame, users: pd.DataFrame, merged: pd.DataFrame) -> str:
    hypotheses = []

    top_events = events["event_name"].value_counts().head(3) if "event_name" in events.columns else None
    if top_events is not None and len(top_events) > 0:
        ev_str = ", ".join([f"{k} ({v})" for k, v in top_events.items()])
        hypotheses.append(
            f"1. Концентрація на топ-подіях: найчастіші події — {ev_str}. "
            f"Варто перевірити, чи не перекривають вони важливі кроки воронки."
        )

    if "marketing_channel" in users.columns:
        ch = users["marketing_channel"].astype(str).value_counts(normalize=True) * 100
        best_ch, best_pct = ch.index[0], ch.iloc[0]
        worst_ch, worst_pct = ch.index[-1], ch.iloc[-1]
        hypotheses.append(
            f"2. Перекос каналів залучення: канал `{best_ch}` дає {best_pct:.1f}% користувачів, "
            f"тоді як `{worst_ch}` — лише {worst_pct:.1f}%. Гіпотеза: варто порівняти активність у подіях по цих каналах."
        )

    if "platform" in users.columns:
        pl = users["platform"].astype(str).value_counts()
        pl_str = ", ".join([f"{k}: {v}" for k, v in pl.items()])
        hypotheses.append(
            f"3. Різниця між платформами: розподіл користувачів — {pl_str}. "
            f"Гіпотеза: на меншій платформі можуть бути баги або гірша конверсія в ключові події."
        )

    if "country" in users.columns:
        c_top = users["country"].astype(str).value_counts().head(3).to_dict()
        hypotheses.append(
            f"4. Географічний фокус: лідери за кількістю користувачів — {c_top}. "
            f"Гіпотеза: локалізація, часові пояси або платіжні сценарії впливають на залученість."
        )

    ev_per_user = len(events) / max(users["user_id"].nunique(), 1)
    hypotheses.append(
        f"5. Середня глибина активності: припадає приблизно {ev_per_user:.1f} подій на користувача "
        f"({len(events)} подій на {users['user_id'].nunique()} унікальних `user_id`). "
        f"Гіпотеза: є вузький сегмент power users із набагато вищою активністю."
    )

    return "Згенеровані гіпотези\n" + "\n".join(hypotheses)


# 4. Executive Summary
def executive_summary(events: pd.DataFrame, users: pd.DataFrame) -> str:
    uniq_users = users["user_id"].nunique() if "user_id" in users.columns else len(users)
    top_ev = events["event_name"].value_counts().index[0] if "event_name" in events.columns else "—"
    top_ch = users["marketing_channel"].value_counts().index[0] if "marketing_channel" in users.columns else "—"

    return (
        "Executive Summary\n"
        f"- Що було виконано: проаналізовано {len(events)} подій та {len(users)} записів користувачів "
        f"({uniq_users} унікальних `user_id`). Найчастіша подія — `{top_ev}`, головний канал — `{top_ch}`.\n"
        "- Чому це важливо: видно ключові точки активності та канали залучення, де зосереджено основний трафік.\n"
        "- Наступні кроки: (1) перевірити активність користувачів у розрізі каналів і платформ; "
        "(2) виділити сегмент найактивніших користувачів; (3) перевірити пропуски та аномалії в подіях."
    )


# 5. Очищення
COUNTRY_MAP = {
    "ua": "UA",
    "ukraine": "UA",
    "україна": "UA",
    "pl": "PL",
    "poland": "PL",
    "de": "DE",
    "germany": "DE",
    "us": "US",
    "usa": "US",
    "united states": "US",
    "gb": "UK",
    "uk": "UK",
    "united kingdom": "UK",
    "br": "BR",
    "nl": "NL",
    "es": "ES",
    "fr": "FR",
    "it": "IT",
    "ca": "CA",
    "in": "IN",
}


def clean_datasets(events: pd.DataFrame, users: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    ev = events.copy()
    us = users.copy()

    before_ev, before_us = len(ev), len(us)
    ev = ev.drop_duplicates()
    us = us.drop_duplicates()

    ev = ev.dropna(subset=["user_id"]).copy()
    us = us.dropna(subset=["user_id"]).copy()

    if "event_name" in ev.columns:
        ev["event_name"] = (
            ev["event_name"]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", "_", regex=True)
        )

    if "event_params" in ev.columns:
        ev["event_params"] = ev["event_params"].astype("string").str.strip()

    if "event_timestamp" in ev.columns:
        ev["event_dt"] = pd.to_datetime(ev["event_timestamp"], format="mixed", errors="coerce")

    if "registration_date" in us.columns:
        us["reg_dt"] = pd.to_datetime(us["registration_date"], format="mixed", errors="coerce")

    if "country" in us.columns:
        c_norm = us["country"].astype("string").str.strip().str.lower()
        us["country"] = c_norm.map(COUNTRY_MAP).fillna(us["country"].astype("string").str.strip()).fillna("unknown")

    if "platform" in us.columns:
        plat_clean = us["platform"].astype("string").str.strip().str.lower()
        plat_map = {"ios": "iOS", "android": "Android"}
        us["platform"] = plat_clean.map(plat_map).fillna(us["platform"].astype("string").str.strip()).fillna("unknown")

    if "marketing_channel" in us.columns:
        us["marketing_channel"] = us["marketing_channel"].astype("string").str.strip().str.lower().fillna("unknown")

    mg = ev.merge(us, on="user_id", how="left")

    report = (
        "Очищення та нормалізація даних\n"
        f"- `events`: було {before_ev} рядків → стало {len(ev)} (після видалення дублікатів та порожніх `user_id`)\n"
        f"- `users`: було {before_us} рядків → стало {len(us)}\n"
        f"- Події після нормалізації: {ev['event_name'].value_counts().to_dict()}\n"
        f"- Платформи після нормалізації: {us['platform'].value_counts().to_dict()}\n"
        f"- Топ-6 країн після уніфікації: {us['country'].value_counts().head(6).to_dict()}\n"
        f"- Канали після нормалізації: {us['marketing_channel'].value_counts().to_dict()}"
    )
    return ev, us, mg, report


# 6. DAU / MAU та Stickiness
def calc_dau_mau(events: pd.DataFrame) -> str:
    if events is None or events.empty:
        return "Таблиця подій порожня."

    required = {"user_id", "event_timestamp"}
    if not required.issubset(events.columns):
        return f"Потрібні колонки {required}, але знайдено: {list(events.columns)}"

    df_t = events.dropna(subset=["user_id", "event_timestamp"]).copy()
    df_t["dt"] = pd.to_datetime(df_t["event_timestamp"], errors="coerce")
    df_t = df_t.dropna(subset=["dt"])

    if df_t.empty:
        return "Не вдалося розпізнати жодної коректної дати в `event_timestamp`."

    df_t["day"] = df_t["dt"].dt.date
    df_t["year_month"] = df_t["dt"].dt.to_period("M")

    dau_by_day = df_t.groupby("day")["user_id"].nunique()
    mau_by_month = df_t.groupby("year_month")["user_id"].nunique()

    avg_dau = dau_by_day.mean()
    max_dau = dau_by_day.max()
    max_dau_day = dau_by_day.idxmax()
    avg_mau = mau_by_month.mean()
    stickiness = (avg_dau / avg_mau * 100) if avg_mau else 0.0

    mau_str = ", ".join([f"{m}: {cnt}" for m, cnt in mau_by_month.items()])

    return (
        "DAU / MAU та Stickiness\n"
        f"- Середній DAU: {avg_dau:.1f} користувачів/день\n"
        f"- Піковий DAU: {max_dau} користувачів (дата: `{max_dau_day}`)\n"
        f"- MAU по місяцях: {mau_str} (середній MAU: {avg_mau:.1f})\n"
        f"- DAU / MAU (stickiness): {stickiness:.2f}%"
    )


# 7. Топ-N сутностей (користувачі, події, країни, канали, платформи)
def top_entities(
    events: pd.DataFrame,
    users: pd.DataFrame,
    merged: pd.DataFrame,
    entity: str = "users",
    n: int = 5,
) -> str:
    if entity == "users":
        top_u = (
            events.dropna(subset=["user_id"])
            .groupby("user_id", as_index=False)
            .size()
            .rename(columns={"size": "events_count"})
            .sort_values("events_count", ascending=False)
            .head(n)
        )
        extra_cols = [c for c in ["country", "platform", "marketing_channel"] if c in users.columns]
        if extra_cols:
            top_u = top_u.merge(users[["user_id"] + extra_cols].drop_duplicates("user_id"), on="user_id", how="left")
        return f"Топ-{n} найактивніших користувачів за кількістю подій\n" + top_u.to_string(index=False)

    if entity == "events":
        vc = events["event_name"].value_counts().head(n)
        total = len(events)
        lines = [f"Топ-{n} подій (`event_name`)"]
        for name, cnt in vc.items():
            lines.append(f"- {name}: {cnt} ({cnt / total * 100:.2f}%)")
        return "\n".join(lines)

    col_map = {
        "countries": "country",
        "channels": "marketing_channel",
        "platforms": "platform",
    }
    col = col_map.get(entity)
    if not col or col not in merged.columns:
        return f"Невідомий тип топу `{entity}` або відсутня колонка `{col}`."

    agg = (
        merged.groupby(col, dropna=False)
        .agg(events_count=("event_name", "count"), unique_users=("user_id", "nunique"))
        .sort_values("events_count", ascending=False)
        .head(n)
    )
    return f"Топ-{n} за `{col}` (події та унікальні користувачі)\n" + agg.to_string()


# 8. Базова воронка подій за унікальними user_id
FUNNEL_ORDER = [
    "open_app",
    "registration",
    "view_content",
    "start_trial",
    "purchase",
    "cancel_subscription",
]


def funnel_analysis(events: pd.DataFrame) -> str:
    if events is None or events.empty or "event_name" not in events.columns or "user_id" not in events.columns:
        return "Недостатньо даних для побудови воронки."

    clean_ev = events.dropna(subset=["user_id", "event_name"]).copy()
    clean_ev["event_name"] = (
        clean_ev["event_name"]
        .astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    present_steps = [s for s in FUNNEL_ORDER if s in set(clean_ev["event_name"].dropna())]
    if not present_steps:
        return "Не знайдено подій для воронки."

    first_users = set(clean_ev[clean_ev["event_name"] == present_steps[0]]["user_id"].unique())
    prev_users = first_users

    lines = ["Воронка подій за унікальними користувачами (логічний порядок)"]
    for idx, step in enumerate(present_steps):
        cur_users = set(clean_ev[clean_ev["event_name"] == step]["user_id"].unique())
        cnt = len(cur_users)
        from_start = (cnt / len(first_users) * 100) if first_users else 0.0
        step_conv = (cnt / len(prev_users) * 100) if (idx > 0 and prev_users) else 100.0
        if idx == 0:
            lines.append(f"- Крок {idx + 1} (`{step}`): {cnt} юзерів (база 100.0%)")
        else:
            lines.append(
                f"- Крок {idx + 1} (`{step}`): {cnt} юзерів "
                f"({step_conv:.1f}% від попереднього кроку, {from_start:.1f}% від першого)"
            )
        prev_users = cur_users

    return "\n".join(lines)


# 9. Аналіз сегменту power users
def power_users_report(events: pd.DataFrame, users: pd.DataFrame) -> str:
    if events is None or events.empty or "user_id" not in events.columns:
        return "Недостатньо даних для аналізу power users."

    per_user = events.dropna(subset=["user_id"]).groupby("user_id").size()
    if per_user.empty:
        return "Немає коректних `user_id` у подіях."

    threshold = per_user.quantile(0.90)
    pu_ids = per_user[per_user >= threshold].index
    pu_events = per_user.loc[pu_ids].sum()
    total_events = len(per_user.values.sum() and per_user) and len(events.dropna(subset=["user_id"]))
    share_pct = (pu_events / total_events * 100) if total_events else 0.0

    lines = [
        "Аналіз сегменту Power Users (топ-10% за активністю)",
        f"- Поріг входу в топ-10%: від {threshold:.0f} подій на користувача",
        f"- Кількість power users: {len(pu_ids)} з {len(per_user)} активних користувачів",
        f"- Частка подій від power users: {pu_events} з {total_events} ({share_pct:.1f}%)",
    ]

    if users is not None and not users.empty and "user_id" in users.columns:
        pu_users = users[users["user_id"].isin(pu_ids)]
        if not pu_users.empty:
            if "marketing_channel" in pu_users.columns:
                top_ch = pu_users["marketing_channel"].astype(str).value_counts().head(3).to_dict()
                lines.append(f"- Топ канали серед power users: {top_ch}")
            if "platform" in pu_users.columns:
                top_pl = pu_users["platform"].astype(str).value_counts().head(3).to_dict()
                lines.append(f"- Платформи серед power users: {top_pl}")

    return "\n".join(lines)


# 10. Роутер запитів природною мовою
def assistant(query: str):
    if not query or not query.strip():
        print(
            "Напиши запит, наприклад: 'почисти дані', 'огляд', 'гіпотези', 'dau/mau', "
            "'топ 10 юзерів', 'канали', 'платформи', 'країни', 'події', 'воронка', 'power users' або 'підсумок'."
        )
        return

    if "events_df" not in globals() or "users_df" not in globals():
        print("Спочатку завантаж events_df та users_df.")
        return

    q = query.lower()
    print(f"Запит: {query}\n")

    ev_use = globals()["events_clean"] if "events_clean" in globals() else events_df
    us_use = globals()["users_clean"] if "users_clean" in globals() else users_df
    mg_use = (
        globals()["merged_clean"]
        if "merged_clean" in globals()
        else ev_use.merge(us_use, on="user_id", how="left")
    )

    nums = [int(x) for x in q.split() if x.isdigit()]
    top_n = nums[0] if nums else 5

    if any(w in q for w in ["почист", "очист", "нормаліз", "пробіл", "регістр", "clean"]):
        print("Код: `ev_c, us_c, mg_c, rep = clean_datasets(events_df, users_df)`\n")
        ev_c, us_c, mg_c, rep = clean_datasets(events_df, users_df)
        globals()["events_clean"] = ev_c
        globals()["users_clean"] = us_c
        globals()["merged_clean"] = mg_c
        print(rep)
    elif any(w in q for w in ["dau", "mau", "stickiness", "активн"]):
        print("Код: `calc_dau_mau(ev_use)`\n")
        print(calc_dau_mau(ev_use))
    elif "топ" in q and any(w in q for w in ["юзер", "користувач", "user"]):
        print(f"Код: `top_entities(ev_use, us_use, mg_use, entity='users', n={top_n})`\n")
        print(top_entities(ev_use, us_use, mg_use, entity="users", n=top_n))
    elif "топ" in q and any(w in q for w in ["країн", "country"]):
        print(f"Код: `top_entities(ev_use, us_use, mg_use, entity='countries', n={top_n})`\n")
        print(top_entities(ev_use, us_use, mg_use, entity="countries", n=top_n))
    elif "топ" in q and any(w in q for w in ["канал", "channel"]):
        print(f"Код: `top_entities(ev_use, us_use, mg_use, entity='channels', n={top_n})`\n")
        print(top_entities(ev_use, us_use, mg_use, entity="channels", n=top_n))
    elif "топ" in q and any(w in q for w in ["платформ", "platform"]):
        print(f"Код: `top_entities(ev_use, us_use, mg_use, entity='platforms', n={top_n})`\n")
        print(top_entities(ev_use, us_use, mg_use, entity="platforms", n=top_n))
    elif "топ" in q and any(w in q for w in ["поді", "event"]):
        print(f"Код: `top_entities(ev_use, us_use, mg_use, entity='events', n={top_n})`\n")
        print(top_entities(ev_use, us_use, mg_use, entity="events", n=top_n))
    elif any(w in q for w in ["eda", "огляд", "пропуск", "дублікат", "якість"]):
        print("Код: `auto_eda(mg_use)`\n")
        print(auto_eda(mg_use))
    elif any(w in q for w in ["гіпотез", "ідеї", "що перевірити"]):
        print("Код: `generate_hypotheses(ev_use, us_use, mg_use)`\n")
        print(generate_hypotheses(ev_use, us_use, mg_use))
    elif any(w in q for w in ["підсумок", "summary", "звіт", "стейкхолдер"]):
        print("Код: `executive_summary(ev_use, us_use)`\n")
        print(executive_summary(ev_use, us_use))
    elif "канал" in q or "channel" in q:
        print("Код: `analyze_segments(us_use, 'marketing_channel')`\n")
        print(analyze_segments(us_use, "marketing_channel"))
    elif "платформ" in q or "platform" in q:
        print("Код: `analyze_segments(us_use, 'platform')`\n")
        print(analyze_segments(us_use, "platform"))
    elif "країн" in q or "country" in q:
        print("Код: `analyze_segments(us_use, 'country')`\n")
        print(analyze_segments(us_use, "country"))
    elif any(w in q for w in ["воронк", "funnel", "конверс"]):
        print("Код: `funnel_analysis(ev_use)`\n")
        print(funnel_analysis(ev_use))
    elif any(w in q for w in ["power", "павер", "найактивн", "перцентил"]):
        print("Код: `power_users_report(ev_use, us_use)`\n")
        print(power_users_report(ev_use, us_use))
    elif "поді" in q or "event" in q:
        code = "ev_use['event_name'].value_counts().head(10)"
        print(f"Код: `{code}`\n")
        print(ev_use["event_name"].value_counts().head(10).to_string())
    else:
        print(
            "Не зовсім розпізнала такий запит. Спробуй: 'почисти дані', 'огляд', 'гіпотези', "
            "'dau/mau', 'топ 10 юзерів', 'канали', 'платформи', 'країни', 'події', "
            "'воронку', 'power users' або 'підсумок'."
        )

import asyncio
import getpass
import json
from pyodide.http import pyfetch

if not globals().get("GEMINI_API_KEY"):
    GEMINI_API_KEY = getpass.getpass("Вставте свій Gemini API key: ").strip()


def _extract_gemini_text(data: dict) -> str:
    candidates = data.get("candidates", [])
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    return "\n".join(part["text"] for part in parts if isinstance(part, dict) and "text" in part).strip()


async def ask_gemini(
    prompt: str,
    context_data: str = "",
    model: str = "gemini-3.8-flash",
    retries: int = 3,
    base_delay: float = 2.0,
) -> str:
    api_key = globals().get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "API-ключ не введено — запит до Gemini пропущено."

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    user_content = f"{prompt}\n\nДані:\n{context_data}" if context_data else prompt

    payload = {
        "system_instruction": {
            "parts": [
                {
                    "text": (
                        "Ти — продуктовий аналітик. Спирайся лише на передані дані, "
                        "не вигадуй цифр і відповідай чітко українською мовою."
                    )
                }
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_content}],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
        },
    }

    last_error = ""
    for attempt in range(1, retries + 1):
        resp = await pyfetch(url, method="POST", headers=headers, body=json.dumps(payload))
        data = await resp.json()

        if resp.status == 200:
            text = _extract_gemini_text(data)
            return text if text else f"Порожня відповідь від Gemini: {data}"

        last_error = f"Помилка Gemini ({resp.status}): {data}"
        if resp.status == 503 and attempt < retries:
            await asyncio.sleep(base_delay * attempt)
            continue
        break

    return last_error


# Перевірка зв'язку + аналіз реальних даних із резервним виводом при 503:
summary_text = executive_summary(events_df, users_df)
reply = await ask_gemini(
    "Зроби короткий аналітичний висновок і 2 ідеї перевірок за цими даними:",
    context_data=summary_text,
)

if reply.startswith("Помилка Gemini (503)"):
    print("Відповідь GEMINI:\n", reply)
    print("\nРезервний локальний аналіз (pandas):\n", generate_hypotheses(events_df, users_df, merged_df))
else:
    print("Відповідь GEMINI:\n", reply)

assistant("Зроби огляд даних та перевір пропуски")
print("-" * 50)

assistant("Запропонуй гіпотези на основі даних")
print("-" * 50)

assistant("Покажи аномалії по каналах і топ подій")
print("-" * 50)

assistant("Зроби короткий підсумок для стейкхолдерів")

assistant("Почисти дані та приведи категорії до єдиного вигляду")

assistant("Побудуй воронку подій")

assistant("Покажи сегмент power users")



