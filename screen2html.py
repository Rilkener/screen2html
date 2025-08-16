#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скриншот(ы) → HTML (Tailwind), multi-shot.

Особенности
- Принимает десктопный скрин (обязателен) + мобильный/планшетный (опцион.)
- Один запрос к LLM с несколькими картинками
- Адаптив: sm ← мобильный, md ← планшет (если дан), lg+ ← десктоп
- Постобработка только для шапки
"""

import argparse
import base64
import os
from typing import List

from bs4 import BeautifulSoup
from openai import OpenAI

PROMPT = """
Ты получишь один или несколько скриншотов одной страницы: сначала десктоп,
затем (опционально) мобильный и/или планшетный.

Задача: сгенерировать ПОЛНЫЙ HTML-документ с TailwindCSS (через CDN), максимально
сохранив структуру, пропорции и визуальные отношения. Вёрстка должна быть адаптивной.

Правила:
1) Выводи только итоговый HTML без комментариев/пояснений.
2) Подключи Tailwind через CDN в <head>. Без стороннего JS/шрифтов.
3) Семантика: используй <header>, <nav>, <main>, <section>, <aside>, <footer>.
4) Адаптивность:
   - lg/xl: строго следуй ДЕСКТОПНОМУ скриншоту.
   - sm: следуй МОБИЛЬНОМУ скриншоту (если он дан). Если не дан — сверни всё в одну колонку.
   - md: следуй ПЛАНШЕТНОМУ скриншоту (если он дан). Иначе — интерполяция между sm и lg.
   - Используй grid/flex: grid-cols-1 sm:grid-cols-2 lg:grid-cols-3, hidden md:flex и т. п.
5) Контейнер верхнего уровня: <div class="max-w-screen-xl mx-auto px-6">.
6) Типографика: h1 text-4xl font-semibold; h2 text-2xl font-semibold; базовый текст text-gray-800; вторичный text-sm text-gray-500.

Изображения и иконки (никаких «битых картинок»):
7)
Если исходный URL изображения неизвестен/недоступен — НЕ оставляй пустые
или битые <img>. Вместо этого вставляй плейсхолдер с https://placehold.co
в нужных пропорциях.

Примеры:
  <img src="https://placehold.co/200x150?text=Image" alt="..." />

Размеры (width×height) подбирай по пропорциям блока (по скриншоту), если
оценить нельзя — используй 200×150. Для alt используй краткое описание по
ближайшему тексту, иначе alt="Image".

8) Ссылки с неизвестным адресом — href="#".
9) Не используй inline-CSS, только утилиты Tailwind.
10) Валидная разметка: один <html>, один <head>, один <body>.
11) Иконки замени на Unicode-символ. Если не можешь выбрать, используй: ⛶
12) Начни сразу с <!DOCTYPE html>
13) Заверши документ корректно закрытыми тегами </body></html>
"""


def encode_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_content_chat(
    desktop: str, mobile: str | None, tablet: str | None, extras: List[str]
) -> List[dict]:
    content = [
        {"type": "text", "text": PROMPT},
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{encode_b64(desktop)}"
            },
        },
    ]
    if mobile:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{encode_b64(mobile)}"
                },
            }
        )
    if tablet:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{encode_b64(tablet)}"
                },
            }
        )
    for path in extras:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{encode_b64(path)}"
                },
            }
        )
    return content


def build_input_responses(
    desktop: str, mobile: str | None, tablet: str | None, extras: List[str]
) -> list:
    items = [{"type": "input_text", "text": PROMPT}]

    def add_img(p: str):
        items.append(
            {
                "type": "input_image",
                "image_url": f"data:image/png;base64,{encode_b64(p)}",
            }
        )

    add_img(desktop)
    if mobile:
        add_img(mobile)
    if tablet:
        add_img(tablet)
    for e in extras:
        add_img(e)

    return [{"role": "user", "content": items}]


def extract_html_from_gpt5(resp) -> str:
    parts = []
    for part in getattr(resp, "output", []) or []:
        for chunk in getattr(part, "content", []) or []:
            if getattr(chunk, "type", None) == "output_text":
                txt = getattr(chunk, "text", None)
                if txt:
                    parts.append(txt)
    return "".join(parts).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="screen2html-dualshot",
        description="Скриншоты (desktop(+mobile/+tablet)) → HTML",
    )
    parser.add_argument("desktop", help="путь к десктопному скриншоту")
    parser.add_argument("--mobile", help="путь к мобильному скриншоту")
    parser.add_argument("--tablet", help="путь к планшетному скриншоту")
    parser.add_argument(
        "--focus",
        action="append",
        default=[],
        help="доп. кроп(ы) для уточнения (можно несколько)",
    )
    parser.add_argument(
        "--api-key", required=True, help="ключ OpenAI или путь к файлу с ключом"
    )
    parser.add_argument("--model", default="gpt-5", help="модель")
    parser.add_argument(
        "--out", default="data/screen2html.html", help="файл для результата"
    )
    args = parser.parse_args()

    api_key = args.api_key
    if os.path.exists(api_key):
        with open(api_key, "r", encoding="utf-8") as f:
            api_key = f.read().strip()

    client = OpenAI(api_key=api_key)

    model = args.model

    # Ветка GPT-5 (Responses API)
    if args.model.startswith("gpt-5"):
        input_items = build_input_responses(
            desktop=args.desktop,
            mobile=args.mobile,
            tablet=args.tablet,
            extras=args.focus,
        )
        resp = client.responses.create(
            model=model,
            input=input_items,
            temperature=1,
        )

        html = extract_html_from_gpt5(resp)

    # Ветка GPT-4/4o (Chat Completions API)
    else:
        content = build_content_chat(
            desktop=args.desktop,
            mobile=args.mobile,
            tablet=args.tablet,
            extras=args.focus,
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=4096,
            temperature=0,
            seed=42,
        )
        html = (resp.choices[0].message.content or "").strip()

    # Общая постобработка
    html = html.replace("```html", "").replace("```", "").strip()
    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"✓ HTML сохранён в {out_path}")


if __name__ == "__main__":
    main()
