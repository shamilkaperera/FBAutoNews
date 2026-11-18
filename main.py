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
from PIL import Image, ImageOps, ImageDraw, ImageFont, ImageFilter
from bs4 import BeautifulSoup
from openai import OpenAI

socket.setdefaulttimeout(30)
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}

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
ACCENT_COLORS = ["#FF3030", "#FFD400", "#FF9B45", "#39BFFF", "#70DB70"]
POSTED_LOG_FILE = "posted_links.txt"
FB_GRAPH_VERSION = os.environ.get("FB_GRAPH_VERSION", "v18.0")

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

# --- CEST TRIGGER AND NEWS WINDOWS ---
def determine_schedule_time(france_now):
    """
    Use CEST (UTC+2) only.

    Trigger windows:
- 07:05 CEST -> Yesterday 18:00 to Today 07:00
- 11:35 CEST -> Today 07:00 to Today 11:30
- 18:05 CEST -> Today 11:30 to Today 18:00

    Facebook publication happens immediately after image generation.
    No Facebook scheduled timestamp is used.
    """

    cest_tz = pytz.FixedOffset(120)

    slots = [
        (7, 5, -1, 18, 0, 7, 0),
        (11, 35, 0, 7, 0, 11, 30),
        (18, 5, 0, 11, 30, 18, 0),
    ]

    for slot_h, slot_m, day_offset, start_h, start_m, end_h, end_m in slots:

        slot_time = france_now.replace(
            hour=slot_h,
            minute=slot_m,
            second=0,
            microsecond=0
        )

        elapsed = (france_now - slot_time).total_seconds()

        if 0 <= elapsed <= 1800:

            start_date = (
                france_now + timedelta(days=day_offset)
            ).date()

            end_date = france_now.date()

            window_start = cest_tz.localize(
                datetime(
                    start_date.year,
                    start_date.month,
                    start_date.day,
                    start_h,
                    start_m
                )
            )

            window_end = cest_tz.localize(
                datetime(
                    end_date.year,
                    end_date.month,
                    end_date.day,
                    end_h,
                    end_m
                )
            )

            print(
                f"Matched CEST trigger: {slot_h:02d}:{slot_m:02d}",
                flush=True
            )

            print(
                f"News collection window: "
                f"{window_start.strftime('%Y-%m-%d %H:%M %Z')} to "
                f"{window_end.strftime('%Y-%m-%d %H:%M %Z')}",
                flush=True
            )

            return None, window_start, window_end

    return None, None, None

def get_best_article(window_start, window_end):
    print(
        f"Fetching France news published between "
        f"{window_start.strftime('%Y-%m-%d %H:%M %Z')} and "
        f"{window_end.strftime('%Y-%m-%d %H:%M %Z')}...",
        flush=True
    )
    candidates = []
    start_ts = window_start.astimezone(pytz.utc).timestamp()
    end_ts = window_end.astimezone(pytz.utc).timestamp()
    posted_links = load_posted_links()

    rss_feeds = [
        "https://www.francetvinfo.fr/france.rss",
        "https://actu.fr/rss.xml",
        "https://www.bfmtv.com/rss/news-24-7/"
    ]

    for feed in rss_feeds:
        try:
            feed_req = requests.get(feed, headers=HEADERS, timeout=15)
            parsed_feed = feedparser.parse(feed_req.content)
            for entry in parsed_feed.entries:
                link = entry.link.strip()
                if link in posted_links:
                    continue
                published = entry.get("published_parsed")
                if not published:
                    continue

                pub_ts = calendar.timegm(published)
                if pub_ts < start_ts or pub_ts > end_ts:
                    continue
                lower_link = link.lower()
                if 'podcast' in lower_link or '/monde/' in lower_link or '/international/' in lower_link:
                    continue

                title = entry.get('title', '')
                summary = clean_html(entry.get('summary', ''))
                score = len(summary)
                candidates.append({
                    'url': link,
                    'title': title,
                    'summary': summary,
                    'score': score
                })
        except Exception as e:
            print(f"Feed parse error ({feed}): {e}", flush=True)

    if not candidates:
        return None

    candidates.sort(key=lambda x: x['score'], reverse=True)
    best_article = candidates[0]

    try:
        full_res = requests.get(best_article['url'], headers=HEADERS, timeout=15)
        full_res.raise_for_status()
        soup = BeautifulSoup(full_res.text, 'html.parser')
        paragraphs = [p.get_text() for p in soup.find_all('p')]
        full_text = " ".join(paragraphs)
        best_article['full_text'] = full_text[:3000] if len(full_text) > 200 else best_article['summary']
    except Exception as e:
        print(f"Full text scrape warning: {e}", flush=True)
        best_article['full_text'] = best_article['summary']

    return best_article

def extract_article_image(article_url):
    try:
        response = requests.get(article_url, headers=HEADERS, timeout=20)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for attribute in [{"property": "og:image"}, {"name": "twitter:image"}]:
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
        response = requests.get(image_url, headers=HEADERS, timeout=20)
        response.raise_for_status()
        raw_image = response.content
        image_array = cv2.imdecode(np.frombuffer(raw_image, np.uint8), cv2.IMREAD_COLOR)
        if image_array is None:
            return None
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(70, 70))
        if len(faces) == 0:
            print("No human face detected. Using conceptual image.")
            return None

        pil_image = Image.open(BytesIO(raw_image)).convert("RGB")
        buffer = BytesIO()
        pil_image.save(buffer, format="JPEG", quality=95)
        buffer.seek(0)
        buffer.name = "article_reference.jpg"
        print("Face detected in article image; identity is not independently verified.")
        return buffer
    except Exception as error:
        print("Reference image processing failed:", error)
        return None

def parse_field(text, field):
    """
    Extract a named section from the AI response.
    Accepts plain labels and common Markdown variants such as **POST:**.
    """
    fields = {
        "POST", "HASHTAGS", "HEADLINE", "SUBTITLE", "VISUAL_TYPE",
        "PERSON_NAME", "VISUAL_SCENE", "ACCENT_WORDS"
    }
    if field not in fields or not text:
        return ""

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    collected = []
    active = False

    label_re = re.compile(
        r"^\s*[*_`#>-]*\s*(POST|HASHTAGS|HEADLINE|SUBTITLE|VISUAL_TYPE|"
        r"PERSON_NAME|VISUAL_SCENE|ACCENT_WORDS)"
        r"(?:\s*:\s*[*_`]*|\s*[*_`]*\s*:\s*|\s*[*_`]*\s*)(.*)$",
        re.IGNORECASE
    )

    for line in lines:
        match = label_re.match(line)
        if match:
            current_label = match.group(1).upper()
            if active and current_label != field:
                break
            if current_label == field:
                active = True
                inline_value = match.group(2).strip()
                if inline_value:
                    collected.append(inline_value)
                continue
            active = False
        elif active:
            collected.append(line)

    return "\n".join(collected).strip().strip("`").strip()

def format_post_paragraphs(post_text):
    """
    Ensure clean double-newline spacing between paragraphs for readability,
    without collapsing intentional paragraph breaks.
    """
    if not post_text:
        return ""
    cleaned = re.sub(r'(?:\s*#[\wÀ-ÿ-]+)+\s*$', '', post_text).strip()
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n|\n', cleaned) if p.strip()]
    return "\n\n".join(paragraphs)

def wrap_words(text, font, draw, max_width):
    words = text.split()
    lines, current = [], []
    for word in words:
        test = " ".join(current + [word])
        if draw.textbbox((0, 0), test, font=font)[2] <= max_width:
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
    Render a bold French news poster using the exact font style, color, stroke, and shadow settings
    from the original prompt (very heavy large headline, proportionally larger subtitle, yellow accents,
    and soft text-shaped black halo/glow).
    """
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)

    bold_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    bold_path = next((p for p in bold_candidates if os.path.exists(p)), None)
    if not bold_path:
        raise RuntimeError("Required DejaVu bold font is not installed.")

    scale = image.width / 1086.0
    margin = int(62 * scale)
    max_width = image.width - margin * 2
    accent_color = "#FFD400"

    headline = re.sub(r"\s+", " ", headline).strip()
    subtitle = re.sub(r"\s+", " ", subtitle).strip()

    accent_set = {
        re.sub(r"^[^\wÀ-ÿ]+|[^\wÀ-ÿ]+$", "", word).lower()
        for word in re.split(r"[,;]", accent_words or "")
        if word.strip()
    }

    def wrap_text(text, font):
        words = text.split()
        lines = []
        current = []
        for word in words:
            candidate = " ".join(current + [word])
            if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
                current.append(word)
            else:
                if current:
                    lines.append(current)
                current = [word]
        if current:
            lines.append(current)
        return lines

    headline_font = None
    headline_lines = []
    headline_size = int(104 * scale)
    min_headline_size = max(58, int(70 * scale))
    max_headline_height = int(image.height * 0.43)

    while headline_size >= min_headline_size:
        candidate_font = ImageFont.truetype(bold_path, headline_size)
        candidate_lines = wrap_text(headline, candidate_font)
        line_height = int(headline_size * 1.00)
        if (len(candidate_lines) <= 5 and
                len(candidate_lines) * line_height <= max_headline_height):
            headline_font = candidate_font
            headline_lines = candidate_lines
            break
        headline_size -= max(1, int(2 * scale))

    if headline_font is None:
        headline_font = ImageFont.truetype(bold_path, min_headline_size)
        headline_lines = wrap_text(headline, headline_font)

    subtitle_size = int(50 * scale)
    subtitle_font = ImageFont.truetype(bold_path, subtitle_size)
    subtitle_lines = wrap_text(subtitle, subtitle_font)

    while len(subtitle_lines) > 2 and subtitle_size > int(38 * scale):
        subtitle_size -= max(1, int(2 * scale))
        subtitle_font = ImageFont.truetype(bold_path, subtitle_size)
        subtitle_lines = wrap_text(subtitle, subtitle_font)

    subtitle_lines = subtitle_lines[:3]

    title_line_height = int(headline_size * 1.00)
    subtitle_line_height = int(subtitle_size * 1.12)
    gap = int(18 * scale)
    bottom_margin = int(66 * scale)
    total_height = (
        len(headline_lines) * title_line_height
        + gap
        + len(subtitle_lines) * subtitle_line_height
    )
    y = max(int(image.height * 0.48), image.height - total_height - bottom_margin)

    def add_fading_text_halo(text, position, font, stroke_width, blur_radius, opacity):
        nonlocal image
        halo_mask = Image.new("L", image.size, 0)
        halo_draw = ImageDraw.Draw(halo_mask)
        halo_draw.text(
            position, text, font=font,
            fill=0, stroke_width=stroke_width, stroke_fill=255
        )
        halo_mask = halo_mask.filter(ImageFilter.GaussianBlur(blur_radius))
        halo_mask = halo_mask.point(lambda value: int(value * opacity / 255))
        black_layer = Image.new("RGB", image.size, (0, 0, 0))
        image = Image.composite(black_layer, image, halo_mask)

    for line_words in headline_lines:
        x = margin
        for word_index, word in enumerate(line_words):
            token = word + (" " if word_index < len(line_words) - 1 else "")
            normalized = re.sub(r"^[^\wÀ-ÿ]+|[^\wÀ-ÿ]+$", "", word).lower()
            color = accent_color if normalized in accent_set else "#FFFFFF"

            add_fading_text_halo(
                token, (x, y), headline_font,
                stroke_width=max(12, int(23 * scale)),
                blur_radius=max(5, int(10 * scale)),
                opacity=105
            )
            draw = ImageDraw.Draw(image)
            draw.text(
                (x, y), token, font=headline_font, fill=color,
                stroke_width=max(1, int(2 * scale)), stroke_fill=color
            )
            x += draw.textbbox((0, 0), token, font=headline_font)[2]
        y += title_line_height

    y += gap
    for line_words in subtitle_lines:
        subtitle_text = " ".join(line_words)
        add_fading_text_halo(
            subtitle_text, (margin, y), subtitle_font,
            stroke_width=max(9, int(17 * scale)),
            blur_radius=max(4, int(8 * scale)),
            opacity=90
        )
        draw = ImageDraw.Draw(image)
        draw.text(
            (margin, y), subtitle_text, font=subtitle_font,
            fill="#FFFFFF", stroke_width=max(1, int(1 * scale)),
            stroke_fill="#FFFFFF"
        )
        y += subtitle_line_height

    return image

def process_with_openai(article):
    print("Generating French post text and visual planning...", flush=True)

    text_prompt = (
        f"You are a professional French senior news journalist. Read and analyze the news article content below:\n"
        f"Title: {article['title']}\n"
        f"Full Content: {article['full_text']}\n\n"
        "Write a detailed, engaging, and professional Facebook post description in French, maintaining a high-end news editorial style (3 to 4 distinct short paragraphs of 1 to 2 sentences each, separated by a blank line so it is easy to read on social media, explaining context, facts, and impact). Do NOT put hashtags inside POST.\n\n"
        "VISUAL PLANNING RULES:\n"
        "Analyse the article and select the most appropriate visual direction.\n\n"
        "VISUAL_TYPE:\n"
        "- PERSON: Only when the central news story is specifically about an identifiable person.\n"
        "- CONCEPT: When the story is about an event, policy, economy, education, environment, conflict, technology, or any subject where a specific person's portrait is not essential.\n\n"
        "PERSON_NAME:\n"
        "- If VISUAL_TYPE is PERSON, provide the main person's name.\n"
        "- Otherwise write NONE.\n\n"
        "VISUAL_SCENE:\n"
        "Describe one powerful, visually clear scene representing the actual news. For PERSON, describe the person and the relevant news context. "
        "For CONCEPT, describe a creative editorial visual without forcing a human character. "
        "CRITICAL: Avoid abstract weighing metaphors or measuring instruments (such as scales, balances, or rulers) "
        "unless the news story is literally about weight, physics, or physical commerce. Instead, use architecture, "
        "objects, documents, streets, or symbolic environments relevant to the story.\n\n"
        "ACCENT_WORDS:\n"
        "Select 2–4 important words from the French headline for accent colouring.\n\n"
        "Provide output STRICTLY in this format, with no introductory or concluding chat:\n"
        "POST:\n[Paragraph 1]\n\n[Paragraph 2]\n\n[Paragraph 3]\n\n"
        "HASHTAGS:\n[4 to 6 relevant professional French hashtags on a single line, e.g. #Lyon #Éducation #Lycée #Justice #Actualité]\n\n"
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
            max_output_tokens=1200
        )

        output_text = (getattr(response, "output_text", None) or "").strip()

        if not output_text:
            extracted_parts = []
            for item in (getattr(response, "output", None) or []):
                for content in (getattr(item, "content", None) or []):
                    content_type = getattr(content, "type", "")
                    content_text = getattr(content, "text", None)
                    if content_type in ("output_text", "text") and content_text:
                        extracted_parts.append(content_text)
                    elif content_type == "refusal" and content_text:
                        print(f"OpenAI refusal: {content_text}", flush=True)
            output_text = "\n".join(extracted_parts).strip()

        if not output_text:
            print("CRITICAL: OpenAI returned no usable text.", flush=True)
            return None

        return output_text

    except Exception as e:
        print(f"CRITICAL OpenAI Text API Error: {type(e).__name__}: {e}", flush=True)
        return None

def generate_news_image(article_url, visual_type, visual_scene, person_name, headline, subtitle, accent_words):
    reference_image = None

    if visual_type.strip().upper() == "PERSON":
        article_image_url = extract_article_image(article_url)
        reference_image = get_person_reference(article_image_url)

    if reference_image:
        subject_instruction = f"""
        MAIN SUBJECT: {person_name}
        Use the supplied article photograph as the visual reference for the main subject. Preserve the visible person's facial features and natural appearance. Do not invent identity details.
        Place the person prominently, occupying approximately 45–55 percent of the composition.
        Do not replace the person with a fictional character.
        """
        print("IMAGE MODE: PERSON REFERENCE EDIT")
    else:
        subject_instruction = f"""
        MAIN SUBJECT: CONCEPTUAL NEWS VISUAL
        Do not force a human character into this image.
        Create an original, powerful editorial visual representing the actual news story.
        Use symbolic objects, environments, architecture, documents, relevant locations, or visual metaphors.
        The main visual concept must be: {visual_scene}
        """
        print("IMAGE MODE: CONCEPTUAL GENERATION")

    prompt = f"""
    Create a premium French news social-media graphic.
    FORMAT: Portrait 3:4 composition. Professional editorial news artwork.
    COMPOSITION LAYOUT: Position the main subject, focal point, and core visual elements entirely within the UPPER and MIDDLE sections (top 70%) of the frame. Keep the LOWER 30% of the composition clear, dark, or uncluttered so text overlays do not cover any key objects.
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

        if not image_response.data or not image_response.data[0].b64_json:
            raise RuntimeError("Image API returned no image.")

        image_bytes = base64.b64decode(image_response.data[0].b64_json)
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        image = ImageOps.fit(
            image,
            TARGET_SIZE,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5)
        )

        image = add_news_text(image, headline, subtitle, accent_words)
        output_path = "final_news_image.png"
        image.save(output_path, format="PNG", optimize=True)
        return output_path

    except Exception as e:
        print(f"CRITICAL Image Generation API Error: {e}", flush=True)
        return None

def post_to_facebook(text, img_filename, schedule_timestamp):
    if not img_filename or not os.path.exists(img_filename):
        print("Aborting Facebook publication: Image file missing.", flush=True)
        return None

    payload = {
        'message': text,
        'access_token': FB_ACCESS_TOKEN
    }

    # Always publish immediately after the image is ready.
    payload['published'] = 'true'

    fb_url = f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{FB_PAGE_ID}/photos"

    try:
        with open(img_filename, 'rb') as f:
            response = requests.post(fb_url, data=payload, files={'source': f}, timeout=30)

        try:
            res_json = response.json()
        except ValueError:
            res_json = {"raw_response": response.text[:1000]}
        if response.status_code not in (200, 201) or 'error' in res_json:
            print(f"Facebook Graph API Error Response: {res_json}", flush=True)
            return None
        return res_json
    except Exception as e:
        print(f"Facebook Network/API Exception: {e}", flush=True)
        return None

def run_system():
    is_manual_run = (GITHUB_EVENT_NAME == "workflow_dispatch")

    if is_manual_run:
        print("Manual Test Run detected! Will post immediately.", flush=True)

        france_tz = pytz.timezone('Europe/Paris')
        france_now = datetime.now(france_tz)

        window_end = france_now
        window_start = france_now - timedelta(hours=6)
        schedule_timestamp = None

    else:
        # Use CEST (UTC+2) consistently throughout the year.
        cest_tz = pytz.FixedOffset(120)
        cest_now = datetime.now(pytz.utc).astimezone(cest_tz)

        schedule_timestamp, window_start, window_end = determine_schedule_time(cest_now)

        if window_start is None or window_end is None:
            print("Outside the three CEST trigger windows. No post will be created.")
            return

    article = get_best_article(window_start, window_end)
    if not article:
        print("No eligible fresh articles found in this window.")
        return

    ai_output = process_with_openai(article)
    if not ai_output:
        print("Process halted securely: Text generation failed.")
        return

    visual_type = parse_field(ai_output, "VISUAL_TYPE")
    person_name = parse_field(ai_output, "PERSON_NAME")
    visual_scene = parse_field(ai_output, "VISUAL_SCENE")
    accent_words = parse_field(ai_output, "ACCENT_WORDS")
    post_raw = parse_field(ai_output, "POST")
    hashtags_raw = parse_field(ai_output, "HASHTAGS")
    headline = parse_field(ai_output, "HEADLINE")
    subtitle = parse_field(ai_output, "SUBTITLE")

    post_formatted = format_post_paragraphs(post_raw)
    hashtags_clean = " ".join(re.findall(r'#[\wÀ-ÿ-]+', hashtags_raw)) or hashtags_raw.strip()

    required_fields = {
        "POST": post_formatted,
        "HASHTAGS": hashtags_clean,
        "HEADLINE": headline,
        "SUBTITLE": subtitle,
        "VISUAL_TYPE": visual_type,
        "VISUAL_SCENE": visual_scene,
        "ACCENT_WORDS": accent_words,
    }
    missing_fields = [name for name, value in required_fields.items() if not value.strip()]
    if missing_fields:
        print(
            "Incomplete AI text response. Missing/unparsed fields: "
            + ", ".join(missing_fields),
            flush=True
        )
        print("AI response (first 2500 characters) for diagnosis:", flush=True)
        print(ai_output[:2500], flush=True)
        return

    if visual_type.upper() not in ("PERSON", "CONCEPT"):
        print("Invalid visual type returned by AI. Halting securely.", flush=True)
        return

    facebook_message = f"{post_formatted}\n\n{hashtags_clean}"

    img_filename = generate_news_image(
        article_url=article['url'],
        visual_type=visual_type,
        visual_scene=visual_scene,
        person_name=person_name,
        headline=headline,
        subtitle=subtitle,
        accent_words=accent_words
    )

    if not img_filename or not os.path.exists(img_filename):
        print("Process halted: Could not generate a valid image poster.")
        return

    print("Publishing selected news to Facebook immediately...", flush=True)

    fb_result = post_to_facebook(facebook_message, img_filename, None)

    if fb_result:
        print(f"FB Result Success: {fb_result}")
        save_posted_link(article['url'])
    else:
        print("Publication failed at Facebook API level.")

        if img_filename and os.path.exists(img_filename):
            os.remove(img_filename)

if __name__ == "__main__":
    run_system()
