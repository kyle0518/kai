"""Read Studio's public opening without modifying messages or their hashes."""
import json


def opening_text(content):
    """Unwrap only the first user message in the v3/v4 Studio format."""
    if not content.lstrip().startswith('{'):
        return content
    try:
        data = json.loads(content)
    except (ValueError, RecursionError):
        return content
    required = {'character_card', 'opening', 'setting'}
    if not isinstance(data, dict) or set(data) not in (required, required | {'user_goal'}):
        return content
    opening = data['opening']
    if (not isinstance(opening, str) or not opening.strip()
            or not isinstance(data['setting'], str)
            or not isinstance(data['character_card'], (str, dict))
            or not isinstance(data.get('user_goal', ''), str)
            or any(0xD800 <= ord(c) <= 0xDFFF for c in opening)):
        return content
    return opening
