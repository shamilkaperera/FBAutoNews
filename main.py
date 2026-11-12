import os
import requests
from bs4 import BeautifulSoup
import cv2
import numpy as np
from datetime import datetime, timedelta
import time
import calendar
import feedparser
import socket
import re
import pytz
import base64
from PIL import Image
from io import BytesIO
from openai import OpenAI

socket.setdefaulttimeout(30)
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}

# --- API KEYS ---
FB_PAGE_ID = os.environ.get("FB_PAGE_ID")
FB_ACCESS_TOKEN = os.environ.get("FB_ACCESS_TOKEN")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
EVENT_NAME = os.environ.get("EVENT_NAME", "")

client = OpenAI(api_key=OPENAI_API_KEY)

# --- SAFE FACE DETECTION SETUP ---
face_cascade = None
try:
    cascade_path = 'haarcascade_frontalface_default.xml'
    if not os.path.exists(cascade_path):
        r = requests.get("https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml", timeout=15)
        with open(cascade_path, 'wb') as f:
            f.write(r.content)
            
    if hasattr(cv2, 'CascadeClassifier'):
        face_cascade = cv2.CascadeClassifier(cascade_path)
    else:
        print("OpenCV loaded but CascadeClassifier is missing. Fallback to GENERATE.", flush=True)
except Exception as e:
    print(f"Face Detection init error: {e}", flush=True)

def clean_html(raw_html):
    return re.sub(re.compile('<.*?>'), '', raw_html)

def determine_schedule_time(france_now):
    current_hour = france_now.hour
    
    if 6 <= current_hour < 9: # 07:00 France Time slot target
        target_time = france_now.replace(hour=8, minute=0, second=0, microsecond=0)
        lookback_hours = 13 
    elif 10 <= current_hour < 13: # 11:30 France Time slot target
        target_time = france_now.replace(hour=12, minute=30, second=0, microsecond=0)
        lookback_hours = 4.5 
    else: # 18:00 France Time slot target
        target_time = france_now.replace(hour=19, minute=0, second=0, microsecond=0)
        lookback_hours = 6.5 

    # Fix: Ensure scheduled time is strictly in the future
    if target_time <= france_now:
        target_time = france_now + timedelta(minutes=10)

    utc_target = target_time.astimezone(pytz.utc)
    unix_timestamp = int(utc_target.timestamp())
    
    return unix_timestamp, lookback_hours

def get_peak_article(lookback_hours):
    print(f"Fetching France news for the last {lookback_hours} hours...", flush=True)
    valid_articles = []
    current_time = time.time()
    lookback_seconds = lookback_hours * 3600
    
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
                if hasattr(entry, 'published_parsed') and entry.published_parsed:
                    if (current_time - calendar.timegm(entry.published_parsed)) > lookback_seconds:
                        continue
                link = entry.link.lower()
                if 'podcast' not in link and '/monde/' not in link and '/international/' not in link:
                    valid_articles.append({
                        'url': entry.link,
                        'title': entry.get('title', ''),
                        'summary': clean_html(entry.get('summary', ''))
                    })
        except: pass
    
    if not valid_articles: return None
    # Select peak article (here taking the first valid, structured for future expansion)
    return valid_articles[0]

def check_for_human_face(article_url):
    if face_cascade is None:
        return "GENERATE"
        
    try:
        res = requests.get(article_url, headers=HEADERS, timeout=15)
        soup = BeautifulSoup(res.text, 'html.parser')
        og_image = soup.find('meta', property='og:image')
        if not og_image: return "GENERATE"
        
        img_url = og_image['content']
        img_resp = requests.get(img_url, headers=HEADERS, timeout=15)
        image_array = np.asarray(bytearray(img_resp.content), dtype="uint8")
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        return img_url if len(faces) > 0 else "GENERATE"
    except: return "GENERATE"

def process_with_openai(article, image_status):
    print("Generating detailed text with gpt-6-luna...", flush=True)
    
    text_prompt = (
        f"You are a professional French news journalist. Read the news article carefully:\n"
        f"Title: {article['title']}\n"
        f"Summary: {article['summary']}\n\n"
        "Write a detailed, engaging, and professional Facebook post in French, similar to a high-end news page style (4 to 5 sentences long, explaining the context, details, and impact). "
        "Also include relevant professional hashtags at the end.\n\n"
        "Provide output EXACTLY in this format, nothing else:\n"
        "POST: [Your detailed multi-sentence French text and hashtags here. NO emojis.]\n"
        "HEADLINE: [Short 8-14 words headline in French for the image]\n"
        "SUBTITLE: [Short subtitle in French for the image]"
    )

    try:
        response = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[{"role": "user", "content": text_prompt}],
            max_completion_tokens=350
        )
        output_text = response.choices[0].message.content
    except Exception as e:
        print(f"OpenAI Text error: {e}", flush=True)
        output_text = f"POST: Actualité en direct en France.\nHEADLINE: {article['title'][:50]}\nSUBTITLE: L'information"

    fb_post, headline, subtitle = output_text, article['title'][:50], "L'information"
    for line in output_text.split('\n'):
        if line.startswith('POST:'): fb_post = line.replace('POST:', '').strip()
        if line.startswith('HEADLINE:'): headline = line.replace('HEADLINE:', '').strip()
        if line.startswith('SUBTITLE:'): subtitle = line.replace('SUBTITLE:', '').strip()

    print("Generating Image with gpt-image-2.6-sunburst...", flush=True)
    
    image_prompt = (
        "Aspect Ratio: 3:4. Background: Solid pure black (#000000), no gradients. "
        "Text Placement: Bottom-left quadrant, left-aligned, generous negative space. "
        f'Headline to write: "{headline}" (Write strictly in pure white, select 2-4 key words to be in one accent color like yellow). '
        f'Subtitle directly below: "{subtitle}" (White text). '
        "Main Subject: Cinematic news portrait. "
    )

    if image_status != "GENERATE":
        image_prompt += f"Use this photo context/reference for the character: {image_status}. "
    
    image_prompt += "Integrate a minimal symbolic graphic representing the news theme (30-50% opacity) blended naturally into the black background. No emojis, no URLs, masterpiece quality."

    img_filename = "generated_news_img.png"
    img_success = False

    try:
        # Using documented standard portrait size (1024x1536) for compatibility
        img_response = client.images.generate(
            model="gpt-image-2.6-sunburst",
            prompt=image_prompt,
            size="1024x1536",
            quality="medium",
            n=1,
        )
        
        # Handling Base64 image response
        if hasattr(img_response.data[0], 'b64_json') and img_response.data[0].b64_json:
            img_data = base64.b64decode(img_response.data[0].b64_json)
        else:
            image_url = img_response.data[0].url
            img_data = requests.get(image_url).content

        # Precise resizing and cropping using Pillow to exact 1086x1448 (3:4 aspect ratio)
        image_obj = Image.open(BytesIO(img_data))
        resized_image = image_obj.resize((1086, 1448), Image.Resampling.LANCZOS)
        resized_image.save(img_filename)
        
        img_success = True
    except Exception as e:
        print(f"Image Generation Error: {e}", flush=True)

    # REMOVED unsafe raw photo fallback to guarantee high-end generated poster aesthetic only
    if not img_success:
        print("Image generation failed. Skipping fallback to maintain design standard.", flush=True)

    return fb_post, img_filename if img_success else None

def post_to_facebook(text, img_filename, article_url, schedule_timestamp):
    has_image = img_filename and os.path.exists(img_filename)
    
    # SAFETY CHECK: Strictly prevent publishing if image generation was unsuccessful
    if not has_image:
        print("Aborting Facebook publication: Valid generated image is missing.", flush=True)
        return {"error": "Publication aborted due to missing image"}

    payload = {
        'message': text,
        'access_token': FB_ACCESS_TOKEN
    }
    
    if schedule_timestamp:
        payload['published'] = 'false'
        payload['scheduled_publish_time'] = schedule_timestamp
    else:
        payload['published'] = 'true'
            
    fb_url = f"https://graph.facebook.com/v18.0/{FB_PAGE_ID}/photos"
    with open(img_filename, 'rb') as f:
        response = requests.post(fb_url, data=payload, files={'source': f}, timeout=30)
        
    return response.json()

def run_system():
    france_tz = pytz.timezone('Europe/Paris')
    france_now = datetime.now(france_tz)
    
    is_manual_run = (EVENT_NAME == "workflow_dispatch")
    
    if is_manual_run:
        print("Manual Test Run detected! Will post immediately.", flush=True)
        lookback_hours = 6 
        schedule_timestamp = None 
    else:
        schedule_timestamp, lookback_hours = determine_schedule_time(france_now)
    
    article = get_peak_article(lookback_hours)
    if not article: 
        print("No articles found in this window.")
        return
        
    image_status = check_for_human_face(article['url'])
    text, img_filename = process_with_openai(article, image_status)
    
    if not img_filename or not os.path.exists(img_filename):
        print("Process halted: Could not generate a valid image poster.")
        return

    if is_manual_run:
        print("Publishing to Facebook Immediately...")
    else:
        print(f"Scheduling to FB for Unix Time: {schedule_timestamp}")
        
    print(f"FB Result: {post_to_facebook(text, img_filename, article['url'], schedule_timestamp)}")
    
    if img_filename and os.path.exists(img_filename): 
        os.remove(img_filename)

if __name__ == "__main__":
    run_system()
