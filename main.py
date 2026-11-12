
def post_to_facebook(text, img_filename, schedule_timestamp):
    if not img_filename or not os.path.exists(img_filename):
        print("Aborting Facebook publication: Image file missing.", flush=True)
        return None

    payload = {
        'message': text,
        'access_token': FB_ACCESS_TOKEN
    }
    
    if schedule_timestamp:
        payload['published'] = 'false'
        payload['scheduled_publish_time'] = schedule_timestamp
    else:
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
    france_tz = pytz.timezone('Europe/Paris')
    france_now = datetime.now(france_tz)
    
    is_manual_run = (GITHUB_EVENT_NAME == "workflow_dispatch")
    
    if is_manual_run:
        print("Manual Test Run detected! Will post immediately.", flush=True)
        lookback_hours = 6 
        schedule_timestamp = None 
    else:
        schedule_timestamp, lookback_hours = determine_schedule_time(france_now)
        if schedule_timestamp is None:
            print("Outside the three France-local publishing windows. No post will be created.")
            return
    
    article = get_best_article(lookback_hours)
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
    post = parse_field(ai_output, "POST")
    headline = parse_field(ai_output, "HEADLINE")
    subtitle = parse_field(ai_output, "SUBTITLE")

    if not all([post, headline, subtitle, visual_type, visual_scene, accent_words]):
        print("Incomplete AI text response fields parsed. Halting securely.", flush=True)
        return

    if visual_type.upper() not in ("PERSON", "CONCEPT"):
        print("Invalid visual type returned by AI. Halting securely.", flush=True)
        return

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

    if is_manual_run:
        print("Publishing selected news to Facebook immediately...")
    else:
        print(f"Scheduling selected news to Facebook for Unix Time: {schedule_timestamp}")
        
    fb_result = post_to_facebook(post, img_filename, schedule_timestamp)
    
    if fb_result:
        print(f"FB Result Success: {fb_result}")
        save_posted_link(article['url'])
    else:
        print("Publication failed at Facebook API level.")
    
    if img_filename and os.path.exists(img_filename): 
        os.remove(img_filename)

if __name__ == "__main__":
    run_system()

