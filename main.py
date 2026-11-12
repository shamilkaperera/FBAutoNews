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

def determine_schedule_time(france_now):
    """
    Run only during the first 30 minutes after one of the three
    France-local publishing slots. GitHub Actions should trigger
    both UTC possibilities to account for daylight saving time.
    """
    slots = [
        (8, 0, 13),
        (12, 30, 4.5),
        (19, 0, 6.5),
    ]

    for hour, minute, lookback_hours in slots:
        slot_time = france_now.replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
        elapsed = (france_now - slot_time).total_seconds()

        if 0 <= elapsed <= 1800:
            scheduled_time = france_now + timedelta(minutes=10)
            utc_target = scheduled_time.astimezone(pytz.utc)
            return int(utc_target.timestamp()), lookback_hours

    return None, None

def get_best_article(lookback_hours):
    print(f"Fetching and ranking France news for the last {lookback_hours} hours...", flush=True)
    candidates = []
