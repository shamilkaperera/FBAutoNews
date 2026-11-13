
import os
import re
import cv2
import numpy as np
import requests
import base64
import random
import socket
import time
import calendar
import feedparser
import pytz
from datetime import datetime, timedelta
from io import BytesIO
from PIL import Image, ImageOps, ImageDraw, ImageFont
from bs4 import BeautifulSoup
from openai import OpenAI

socket.setdefaulttimeout(30)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

# --- API KEYS & ENV ---
FB_PAGE_ID = os.environ.get("FB_PAGE_ID")
FB_ACCESS_TOKEN = os.environ.get("FB_ACCESS_TOKEN")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
GITHUB_EVENT_NAME = os.environ.get("GITHUB_EVENT_NAME", "")

if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY environment variable.")

if not FB_PAGE_ID or not FB_ACCESS_TOKEN:
    raise RuntimeError("Missing FB_PAGE_ID or FB_ACCESS_TOKEN environment variable.")

client = OpenAI(api_key=OPENAI_API_KEY)

# --- CONFIGURATIONS ---
IMAGE_MODEL = "gpt-image-2.6-sunburst"
TEXT_MODEL = "gpt-6-luna"
TARGET_SIZE = (1086, 1448)

ACCENT_COLORS = [
    "#FF3030",
    "#FFD400",
    "#FF9B45",
    "#39BFFF",
    "#70DB70"
]

POSTED_LOG_FILE = "posted_links.txt"

FB_GRAPH_VERSION = os.environ.get("FB_GRAPH_VERSION") or "v18.0"


# --- DUPLICATE PREVENTION STORAGE ---
def load_posted_links():
    if os.path.exists(POSTED_LOG_FILE):
        with open(POSTED_LOG_FILE, "r") as f:
            return set(line.strip() for line in f if line.strip())

    return set()


def save_posted_link(url):
    posted = load_posted_links()
    posted.add(url.strip())

    with open(POSTED_LOG_FILE, "w") as f:
        for link in posted:
            f.write(link + "\n")


# --- SAFE FACE DETECTION SETUP ---
face_cascade = None

try:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

except Exception as e:
    print(f"Face Detection init error: {e}", flush=True)


def clean_html(raw_html):
    return re.sub(re.compile('<.*?>'), '', raw_html)


def determine_schedule_time(france_now):
    slots = [
        (7, 0, "07:00"),
        (11, 30, "11:30"),
        (18, 0, "18:00"),
    ]

    for hour, minute, slot_label in slots:

        slot_time = france_now.replace(
            hour=hour,
            minute=minute,
            second=0,
            microsecond=0
        )

        elapsed = (france_now - slot_time).total_seconds()

        if 0 <= elapsed <= 1800:

            if slot_label == "07:00":

                window_start = france_now.tzinfo.localize(
                    datetime.combine(
                        france_now.date() - timedelta(days=1),
                        datetime.min.time()
                    ).replace(hour=18, minute=0)
                )

            elif slot_label == "11:30":

                window_start = france_now.replace(
                    hour=7,
                    minute=0,
                    second=0,
                    microsecond=0
                )

            else:

                window_start = france_now.replace(
                    hour=11,
                    minute=30,
                    second=0,
                    microsecond=0
                )

            window_end = slot_time

            return (
                int(window_start.astimezone(pytz.utc).timestamp()),
                int(window_end.astimezone(pytz.utc).timestamp()),
                slot_label,
            )

    return None, None, None


def get_best_article(window_start_ts, window_end_ts):

    print(
        "Fetching France news published strictly between "
        f"{datetime.fromtimestamp(window_start_ts, pytz.utc).astimezone(pytz.timezone('Europe/Paris')):%Y-%m-%d %H:%M %Z} "
        "and "
        f"{datetime.fromtimestamp(window_end_ts, pytz.utc).astimezone(pytz.timezone('Europe/Paris')):%Y-%m-%d %H:%M %Z}...",
        flush=True,
    )

    candidates = []
    posted_links = load_posted_links()

    rss_feeds = [
        "https://www.francetvinfo.fr/france.rss",
        "https://actu.fr/rss.xml",
        "https://www.bfmtv.com/rss/news-24-7/",
    ]

    for feed in rss_feeds:

        try:
            feed_req = requests.get(
                feed,
                headers=HEADERS,
                timeout=15
            )

            feed_req.raise_for_status()

            parsed_feed = feedparser.parse(feed_req.content)

            for entry in parsed_feed.entries:

                link = entry.get("link", "").strip()

                if not link or link in posted_links:
                    continue

                published = entry.get("published_parsed")

                if not published:
                    continue

                published_ts = calendar.timegm(published)

                if not (window_start_ts <= published_ts < window_end_ts):
                    continue

                lower_link = link.lower()

                if (
                    "podcast" in lower_link
                    or "/monde/" in lower_link
                    or "/international/" in lower_link
                ):
                    continue

                title = entry.get("title", "")
                summary = clean_html(entry.get("summary", ""))

                candidates.append({
                    "url": link,
                    "title": title,
                    "summary": summary,
                    "score": len(summary),
                })

        except Exception as e:
            print(f"Feed parse error ({feed}): {e}", flush=True)

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best_article = candidates[0]

    try:
        full_res = requests.get(
            best_article["url"],
            headers=HEADERS,
            timeout=15
        )

        full_res.raise_for_status()

        soup = BeautifulSoup(full_res.text, "html.parser")

        paragraphs = [
            p.get_text(" ", strip=True)
            for p in soup.find_all("p")
        ]

        full_text = " ".join(paragraphs)

        best_article["full_text"] = (
            full_text[:3000]
            if len(full_text) > 200
            else best_article["summary"]
        )

    except Exception as e:
        print(f"Full text scrape warning: {e}", flush=True)
        best_article["full_text"] = best_article["summary"]

    return best_article


def extract_article_image(article_url):

    try:
        response = requests.get(
            article_url,
            headers=HEADERS,
            timeout=20
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for attribute in [
            {"property": "og:image"},
            {"name": "twitter:image"}
        ]:

            tag = soup.find("meta", attrs=attribute)

            if tag and tag.get("content"):
                return tag["content"]

    except Exception as error:
        print("Article image extraction failed:", error)

    return None


def get_person_reference(image_url):

    if not image_url or face_cascade is None:
        return None

    try:
        response = requests.get(
            image_url,
            headers=HEADERS,
            timeout=20
        )

        response.raise_for_status()

        raw_image = response.content

        image_array = cv2.imdecode(
            np.frombuffer(raw_image, np.uint8),
            cv2.IMREAD_COLOR
        )

        if image_array is None:
            return None

        gray = cv2.cvtColor(
            image_array,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(70, 70)
        )

        if len(faces) == 0:
            print("No human face detected. Using conceptual image.")
            return None

        pil_image = Image.open(
            BytesIO(raw_image)
        ).convert("RGB")

        buffer = BytesIO()

        pil_image.save(
            buffer,
            format="JPEG",
            quality=95
        )

        buffer.seek(0)
        buffer.name = "article_reference.jpg"

        print(
            "Face detected in article image; identity is not independently verified."
        )

        return buffer

    except Exception as error:
        print("Reference image processing failed:", error)
        return None


# --- FIXED AI RESPONSE FIELD PARSER ---
def parse_field(text, field):

    valid_fields = (
        r"POST|HEADLINE|SUBTITLE|VISUAL_TYPE|"
        r"PERSON_NAME|VISUAL_SCENE|ACCENT_WORDS"
    )

    pattern = (
        rf"^[ \t]*{re.escape(field)}[ \t]*:"
        rf"[ \t]*(.*?)(?=^[ \t]*(?:{valid_fields})[ \t]*:|\Z)"
    )

    match = re.search(
        pattern,
        text,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL
    )

    return match.group(1).strip() if match else ""


def wrap_words(text, font, draw, max_width):

    words = text.split()

    lines = []
    current = []

    for word in words:

        test = " ".join(current + [word])

        if draw.textbbox(
            (0, 0),
            test,
            font=font
        )[2] <= max_width:

            current.append(word)

        else:

            if current:
                lines.append(current)

            current = [word]

    if current:
        lines.append(current)

    return lines


def add_news_text(image, headline, subtitle, accent_words):

    """
    Render exact French text with enhanced font sizes, wider spread
    character drop-shadow (no square background boxes), and higher vertical
    positioning to protect the main subject / graphic objects in the image.
    """

    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)

    bold_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    regular_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

    margin = 70
    max_width = image.width - margin * 2

    accent_color = random.choice(ACCENT_COLORS)

    accent_set = {
        word.strip(".,!?;:«»'’").lower()
        for word in re.split(r"[,;]", accent_words)
        if word.strip()
    }

    # Larger headline font sizing
    headline_size = 68

    while headline_size >= 46:

        headline_font = ImageFont.truetype(
            bold_path,
            headline_size
        )

        headline_lines = wrap_words(
            headline,
            headline_font,
            draw,
            max_width
        )

        if len(headline_lines) <= 4:
            break

        headline_size -= 2

    headline_lines = headline_lines[:4]

    # Larger subtitle font size
    subtitle_font = ImageFont.truetype(
        regular_path,
        32
    )

    subtitle_lines = wrap_words(
        subtitle,
        subtitle_font,
        draw,
        max_width
    )[:2]

    headline_line_height = int(headline_size * 1.22)
    subtitle_line_height = 42

    total_height = (
        len(headline_lines) * headline_line_height
        + 18
        + len(subtitle_lines) * subtitle_line_height
    )

    # Positioned higher up on the image canvas
    y = max(
        image.height - total_height - 110,
        int(image.height * 0.45)
    )

    for line in headline_lines:

        x = margin

        for word in line:

            token = word + " "

            normalized = word.strip(
                ".,!?;:«»'’"
            ).lower()

            color = (
                accent_color
                if normalized in accent_set
                else "#FFFFFF"
            )

            # Increased shadow offset range (-5 to +5)
            shadow_offset = 5

            for dx in range(-shadow_offset, shadow_offset + 1):

                for dy in range(-shadow_offset, shadow_offset + 1):

                    if dx != 0 or dy != 0:

                        draw.text(
                            (x + dx, y + dy),
                            token,
                            font=headline_font,
                            fill="#000000"
                        )

            # Draw main text over shadow
            draw.text(
                (x, y),
                token,
                font=headline_font,
                fill=color,
                stroke_width=0
            )

            x += draw.textbbox(
                (0, 0),
                token,
                font=headline_font
            )[2]

        y += headline_line_height

    y += 12

    for line in subtitle_lines:

        sub_text = " ".join(line)

        # Wider spread shadow for subtitle as well
        shadow_offset = 3

        for dx in range(-shadow_offset, shadow_offset + 1):

            for dy in range(-shadow_offset, shadow_offset + 1):

                if dx != 0 or dy != 0:

                    draw.text(
                        (margin + dx, y + dy),
                        sub_text,
                        font=subtitle_font,
                        fill="#000000"
                    )

        draw.text(
            (margin, y),
            sub_text,
            font=subtitle_font,
            fill="#FFFFFF"
        )

        y += subtitle_line_height

    return image


def process_with_openai(article):

    print(
        "Generating French post text and visual planning...",
        flush=True
    )

    text_prompt = (
        f"You are a professional French senior news journalist. Read and analyze the news article content below:\n"
        f"Title: {article['title']}\n"
        f"Full Content: {article['full_text']}\n\n"

        "Write a detailed, engaging, and professional Facebook post in French, maintaining a high-end news editorial style (4 to 5 sentences long, explaining context, facts, and impact). "
        "Include relevant professional hashtags at the end.\n\n"

        "VISUAL PLANNING RULES:\n"
        "Analyse the article and select the most appropriate visual direction.\n\n"

        "VISUAL_TYPE:\n"
        "- PERSON: Only when the central news story is specifically about an identifiable person.\n"
        "- CONCEPT: When the story is about an event, policy, economy, education, environment, conflict, technology, or any subject where a specific person's portrait is not essential.\n\n"

        "PERSON_NAME:\n"
        "- If VISUAL_TYPE is PERSON, provide the main person's name.\n"
        "- Otherwise write NONE.\n\n"

        "VISUAL_SCENE:\n"
        "Describe one powerful, visually clear scene representing the actual news. For PERSON, describe the person and the relevant news context. For CONCEPT, describe a creative editorial visual without forcing a human character.\n\n"

        "ACCENT_WORDS:\n"
        "Select 2–4 important words from the French headline for accent colouring.\n\n"

        "Provide output STRICTLY in this format, with no introductory or concluding chat:\n"

        "POST:\n[French Facebook post]\n\n"

        "HEADLINE:\n[French headline, maximum 14 words]\n\n"

        "SUBTITLE:\n[Short French subtitle]\n\n"

        "VISUAL_TYPE:\n[PERSON or CONCEPT]\n\n"

        "PERSON_NAME:\n[Name or NONE]\n\n"

        "VISUAL_SCENE:\n[Detailed visual description]\n\n"

        "ACCENT_WORDS:\n[2–4 French headline words]"
    )

    try:

        response = client.responses.create(
            model=TEXT_MODEL,
            input=text_prompt,
            max_output_tokens=1200,
        )

        output_text = response.output_text

        if not output_text or not output_text.strip():

            print(
                "CRITICAL OpenAI Text API Error: The API returned an empty text response.",
                flush=True,
            )

            print(
                f"Response status: {getattr(response, 'status', 'unknown')}",
                flush=True
            )

            return None

        return output_text.strip()

    except Exception as e:

        print(
            f"CRITICAL OpenAI Text API Error: {type(e).__name__}: {e}",
            flush=True,
        )

        return None


def generate_news_image(
    article_url,
    visual_type,
    visual_scene,
    person_name,
    headline,
    subtitle,
    accent_words
):

    reference_image = None

    if visual_type.strip().upper() == "PERSON":

        article_image_url = extract_article_image(article_url)

        reference_image = get_person_reference(
            article_image_url
        )

    if reference_image:

        subject_instruction = f"""
        MAIN SUBJECT: {person_name}
        Use the supplied article photograph as the visual reference for the main subject. Preserve the visible person's facial features and natural appearance. Do not invent identity details.
        Place the person prominently, occupying approximately 45–55 percent of the composition, keeping the primary subject centered or slightly higher up so lower text overlays do not obscure critical features.
        Do not replace the person with a fictional character.
        """

        print("IMAGE MODE: PERSON REFERENCE EDIT")

    else:

        subject_instruction = f"""
        MAIN SUBJECT: CONCEPTUAL NEWS VISUAL
        Do not force a human character into this image.
        Create an original, powerful editorial visual representing the actual news story.
        Use symbolic objects, environments, architecture, documents, relevant locations, or visual metaphors.
        Ensure the main focal point is centered or positioned in the upper half of the frame.
        The main visual concept must be: {visual_scene}
        """

        print("IMAGE MODE: CONCEPTUAL GENERATION")

    prompt = f"""
    Create a premium French news social-media graphic.
    FORMAT: Portrait 3:4 composition. Professional editorial news artwork.
    BACKGROUND: Solid pure black (#000000). No gradients, no textures, no particles.
    {subject_instruction}
    SYMBOLIC ELEMENT: {visual_scene}
    Blend the symbolic visual naturally into the black background. Use subtle opacity and cinematic lighting. Keep the main subject visually dominant.
    DESIGN: Minimalist, high-contrast, professional broadcast news aesthetic. Swiss-inspired editorial layout. Cinematic lighting. Clean composition. Strong negative space.
    TEXT: Do not generate any text, letters, numbers, logos or watermarks. Exact French typography will be added separately.
    STRICTLY AVOID: English text, fake logos, random letters, extra people, clutter, borders, gradients, split compositions, distorted faces and unrelated objects.
    VISUAL QUALITY: Ultra-detailed, sharp, professional editorial photography and premium news graphic art direction.
    """

    try:

        if reference_image:

            image_response = client.images.edit(
                model=IMAGE_MODEL,
                image=reference_image,
                prompt=prompt,
                size="1024x1536",
                quality="medium",
                n=1
            )

        else:

            image_response = client.images.generate(
                model=IMAGE_MODEL,
                prompt=prompt,
                size="1024x1536",
                quality="medium",
                n=1
            )

        if (
            not image_response.data
            or not image_response.data[0].b64_json
        ):
            raise RuntimeError("Image API returned no image.")

        image_bytes = base64.b64decode(
            image_response.data[0].b64_json
        )

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image = ImageOps.fit(
            image,
            TARGET_SIZE,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5)
        )

        image = add_news_text(
            image,
            headline,
            subtitle,
            accent_words
        )

        output_path = "final_news_image.png"

        image.save(
            output_path,
            format="PNG",
            optimize=True
        )

        return output_path

    except Exception as e:

        print(
            f"CRITICAL Image Generation API Error: {e}",
            flush=True
        )

        return None


def post_to_facebook(text, img_filename):

    if not img_filename or not os.path.exists(img_filename):

        print(
            "Aborting Facebook publication: Image file missing.",
            flush=True
        )

        return None

    payload = {
        "message": text,
        "access_token": FB_ACCESS_TOKEN,
        "published": "true",
    }

    fb_url = (
        f"https://graph.facebook.com/"
        f"{FB_GRAPH_VERSION}/{FB_PAGE_ID}/photos"
    )

    try:

        with open(img_filename, "rb") as image_file:

            response = requests.post(
                fb_url,
                data=payload,
                files={"source": image_file},
                timeout=60,
            )

        try:
            res_json = response.json()

        except ValueError:
            res_json = {
                "raw_response": response.text[:1000]
            }

        if (
            response.status_code not in (200, 201)
            or "error" in res_json
        ):

            print(
                f"Facebook Graph API Error Response: {res_json}",
                flush=True
            )

            return None

        return res_json

    except Exception as e:

        print(
            f"Facebook Network/API Exception: {e}",
            flush=True
        )

        return None


def run_system():

    france_tz = pytz.timezone("Europe/Paris")

    france_now = datetime.now(france_tz)

    is_manual_run = (
        GITHUB_EVENT_NAME == "workflow_dispatch"
    )

    if is_manual_run:

        print(
            "Manual workflow run detected. This run will publish immediately.",
            flush=True
        )

        window_end_ts = int(
            france_now.astimezone(pytz.utc).timestamp()
        )

        window_start_ts = window_end_ts - (6 * 60 * 60)

        slot_label = "MANUAL TEST"

    else:

        window_start_ts, window_end_ts, slot_label = (
            determine_schedule_time(france_now)
        )

        if window_start_ts is None:

            print(
                "Outside the three France-local publishing windows. "
                "No post will be created.",
                flush=True,
            )

            return

    print(
        f"Publishing slot: {slot_label}",
        flush=True
    )

    article = get_best_article(
        window_start_ts,
        window_end_ts
    )

    if not article:

        print(
            "No eligible fresh articles found in this window.",
            flush=True
        )

        return

    print(
        f"Selected article: {article['title']}",
        flush=True
    )

    print(
        f"Article URL: {article['url']}",
        flush=True
    )

    ai_output = process_with_openai(article)

    if not ai_output:

        print(
            "Process halted securely: Text generation failed.",
            flush=True
        )

        return

    # --- EXTRACT AI RESPONSE FIELDS ---
    visual_type = parse_field(ai_output, "VISUAL_TYPE")
    person_name = parse_field(ai_output, "PERSON_NAME")
    visual_scene = parse_field(ai_output, "VISUAL_SCENE")
    accent_words = parse_field(ai_output, "ACCENT_WORDS")
    post = parse_field(ai_output, "POST")
    headline = parse_field(ai_output, "HEADLINE")
    subtitle = parse_field(ai_output, "SUBTITLE")

    # --- IMPROVED VALIDATION ---
    required_fields = {
        "POST": post,
        "HEADLINE": headline,
        "SUBTITLE": subtitle,
        "VISUAL_TYPE": visual_type,
        "VISUAL_SCENE": visual_scene,
        "ACCENT_WORDS": accent_words,
    }

    missing_fields = [
        name
        for name, value in required_fields.items()
        if not value or not value.strip()
    ]

    if missing_fields:

        print(
            f"Missing AI response fields: {', '.join(missing_fields)}",
            flush=True
        )

        print(
            f"AI response for diagnosis:\n{ai_output[:3000]}",
            flush=True
        )

        return

    if visual_type.strip().upper() not in ("PERSON", "CONCEPT"):

        print(
            "Invalid visual type returned by AI. Halting securely.",
            flush=True
        )

        return

    # --- IMAGE GENERATION ---
    img_filename = generate_news_image(
        article_url=article["url"],
        visual_type=visual_type,
        visual_scene=visual_scene,
        person_name=person_name,
        headline=headline,
        subtitle=subtitle,
        accent_words=accent_words,
    )

    if (
        not img_filename
        or not os.path.exists(img_filename)
    ):

        print(
            "Process halted: Could not generate a valid image poster.",
            flush=True
        )

        return

    # --- FACEBOOK PUBLICATION ---
    print(
        "Publishing selected news to Facebook immediately...",
        flush=True
    )

    fb_result = post_to_facebook(
        post,
        img_filename
    )

    if fb_result:

        print(
            f"Facebook publication succeeded: {fb_result}",
            flush=True
        )

        save_posted_link(article["url"])

    else:

        print(
            "Publication failed at Facebook API level.",
            flush=True
        )

    if os.path.exists(img_filename):
        os.remove(img_filename)


if __name__ == "__main__":
    run_system()
