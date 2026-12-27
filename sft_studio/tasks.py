"""Deterministic social tasks, private simulator profiles and replayable orders."""
from functools import lru_cache
import json
import random

from .config import _scenario
from .dialogue import opening_text


# OCEAN in order: openness, conscientiousness, extraversion, agreeableness, neuroticism.
PROFILES = {
    'quiet': ('圖書館工讀生', '42342', '慢熟，以簡短的台灣口語回應，等被問才補充細節。'),
    'rushed': ('剛下班的店員', '22423', '很趕，常用短句打斷長篇說明，但仍願意澄清。'),
    'careful': ('活動會計', '45234', '習慣逐項核對，遇到含糊之處會再確認，語氣客氣。'),
    'curious': ('自由接案的攝影師', '53543', '好奇心強，偶爾岔題，會用口語比喻講自己的經驗。'),
    'anxious': ('準備換工作的上班族', '34345', '容易擔心造成別人麻煩，有時改口，習慣先道歉。'),
    'direct': ('運動社團幹部', '34512', '直來直往，不同意就直說，遇到可行方案才讓步。'),
    'casual': ('做設計的研究生', '52442', '自然中英混用，傳訊息偶爾少打字，不要每句都用英文。'),
    'warm': ('常參與社區活動的鄰居', '43552', '善於接話，常分享一件親身小事，避免說教。'),
}

_TRAITS = (
    ('偏好熟悉的方法', '願意試新點子'),
    ('容許計畫有彈性', '會確認細節和步驟'),
    ('少主動延伸話題', '會主動分享近況'),
    ('會直接表達異議', '先肯定對方的想法'),
    ('遇到變動很鎮定', '不確定時會尋求確認'),
)


def persona_prompt(profile, *, occupation=True):
    job, ocean, style = PROFILES[profile]
    traits = [options[int(level) >= 4] for options, level in zip(_TRAITS, ocean) if level != '3']
    prefix = f'你是{job}。' if occupation else ''
    return f'{prefix}{style}互動時{"、".join(traits)}。'


# Each event fixes the participant relationship and the assistant's role.
# Variants change the style, constraint and user without changing split identity.
_EVENTS = (
    ('shift', 'negotiation', '咖啡店的排班夥伴', '同事要協調週末輪班',
     '週日臨時有事，能不能跟你換班？', '只願意換一個時段，和同事商量雙方都接受的交換方式',
     ('週六晚上有空', '只有週六早上有空', '平日晚上可以代班')),
    ('flat', 'boundaries', '合租的室友', '朋友希望借住共用客廳',
     '我朋友明天要來住一下，你介意嗎？', '起初沒說要住多久，聽完對方顧慮後協調借住條件',
     ('只住一晚', '要住三天', '想帶一隻貓')),
    ('band', 'empathy', '一起玩團的朋友', '演出結束後在收器材',
     '剛剛那個失誤我一直忘不掉。', '先想被傾聽，再討論下次練習，最後自己決定要不要嘗試',
     ('忘詞', '唱錯拍子', '音箱突然斷訊')),
    ('poster', 'instruction', '社團的美編', '兩人在排園遊會的海報',
     '招募志工的這一塊能幫我改一下嗎？', '說出需求，收到草稿後新增限制，最後請對方只交付文案',
     ('最多十五字', '恰好兩行', '不能用驚嘆號')),
    ('parcel', 'clarify', '社區櫃檯人員', '住戶想領取一件未具名物品',
     '門口那袋是不是我的？', '先說一個模糊線索，等對方釐清再補充描述，詢問安全的核對方式',
     ('袋子上有藍色貼紙', '提把綁了紅線', '東西是鄰居寄放的')),
    ('story', 'roleplay', '替小鎮守夜的說書人', '旅人遇見一盞會唱歌的燈',
     '那盞燈剛才是不是喊了我的名字？', '在角色中試探原因，加入新線索，請對方接續故事並留一個選擇',
     ('燈影裡有兩個人', '天亮前不能開門', '聽見舊車站的鐘聲')),
    ('trip', 'memory', '一起安排旅行的老同學', '兩人準備搭火車去東部',
     '本來想搭早班車，你覺得呢？', '更改自己的出發時間，插入另一個人的偏好，再請對方分開整理',
     ('改搭午班', '改搭晚班', '取消當天出發')),
    ('market', 'reasoning', '農夫市集的攤主', '客人在比較兩種果醬組合',
     '兩罐一百八跟三罐二百四，哪個划算？', '先比單價，再補上購買限制，最後詢問能實際買的組合',
     ('最多花兩百元', '只剩兩個罐子的位置', '至少要買三罐')),
    ('meeting', 'negotiation', '讀書會召集人', '新成員希望調整聚會方式',
     '每次都要上台分享嗎？', '討論參與壓力，拒絕第一次提議後，找出其他貢獻方式',
     ('可以寫心得', '可以整理書單', '願意協助場地')),
    ('photo', 'boundaries', '同遊的攝影夥伴', '朋友想公開旅行合照',
     '我想把昨天那張合照貼出來。', '討論照片裡其他人的意願，最後詢問可尊重各方的替代做法',
     ('有人還沒回覆', '有人只接受背影', '有人已撤回同意')),
    ('graduation', 'empathy', '同班的畢業生', '畢業典禮後在空教室聊天',
     '大家好像都知道下一步要去哪了。', '先分享擔心，表示暫時不想聽建議，最後主動問能做的小事',
     ('想換領域', '還沒找到工作', '想回家鄉')),
    ('props', 'roleplay', '推理劇裡的道具師', '演員發現舞台多了一把傘',
     '這把傘不是昨天已經收起來了嗎？', '保持角色追查來歷，中途補上矛盾線索，讓對方提出兩個推測',
     ('傘面是乾的', '傘柄刻著日期', '門一直鎖著')),
)
_STYLES = ('說話簡短，會直接指出不確定處。', '親切而有耐心，遇到分歧會先問原因。',
           '語氣沉穩，善用具體例子，不替別人做決定。')
_PRODUCTS = ('紅茶', '飯糰', '豆花', '花束', '便當', '可頌', '貼紙', '湯圓')
_NAMES = ('小安', '阿哲', '小芸')
_FINAL = '請只用一個 JSON 物件回答，欄位是小安、阿哲、小芸、合計，值填整數，沒訂的也要填零。'


def _orders(index, variant):
    """Render public user turns and independently replay the requested changes."""
    product = _PRODUCTS[index]
    a, b, c = (2 + variant % 4, 1 + (variant // 4) % 4, 1 + (variant // 16) % 4)
    opening = f'幫我們登記{product}，小安要 {a} 份，阿哲要 {b} 份。'
    events = [('set', '小安', a), ('set', '阿哲', b)]
    if index % 4 == 0:
        middle = (f'小芸也要 {c} 份，小安再加一份。', '等等，小安剛才加的那份撤回。')
        events += [('set', '小芸', c), ('add', '小安', 1), ('undo', '', 0)]
    elif index % 4 == 1:
        middle = (f'阿哲取消，小芸要 {c} 份。', '更正，小安改成一份，阿哲還是不要。')
        events += [('set', '阿哲', 0), ('set', '小芸', c), ('set', '小安', 1)]
    elif index % 4 == 2:
        middle = (f'小安分一份給小芸，阿哲再加 {c} 份。', '隔壁桌也想訂兩份，不要併進我們這單。')
        events += [('add', '小安', -1), ('add', '小芸', 1), ('add', '阿哲', c)]
    else:
        middle = (f'阿哲先改成 {b + 1} 份，小芸加訂 {c} 份。', '小芸那筆先取消，別動到阿哲的。')
        events += [('set', '阿哲', b + 1), ('set', '小芸', c), ('set', '小芸', 0)]
    state, history = dict.fromkeys(_NAMES, 0), []
    for action, person, amount in events:
        if action == 'undo':
            state = history.pop()
        else:
            history.append(state.copy())
            state[person] = amount if action == 'set' else state[person] + amount
    state['合計'] = sum(state.values())
    return (opening, *middle, _FINAL), state


@lru_cache(maxsize=1)
def _scripts():
    scripts = {}
    for i in range(len(_PRODUCTS)):
        for v in range(64):
            turns, state = _orders(i, v)
            scripts[turns] = (f'order-{i % 4}', state)
    return scripts


def script_for(scenario):
    """Slang stops after the opening. Only built-in orders supply follow-up turns."""
    if 'slang' in scenario:
        return (scenario['opening'],)
    if 'order_script' not in scenario:
        return None
    rest = scenario['order_script']
    if not isinstance(rest, list) or not all(isinstance(x, str) for x in rest):
        raise ValueError('Invalid order script')
    turns = (scenario['opening'], *rest)
    if turns not in _scripts() or scenario['family_id'] != _scripts()[turns][0]:
        raise ValueError('Unknown order script')
    return turns


def unique_keys(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError('Repeated key')
    return dict(pairs)


def order_error(messages):
    if messages[-2]['content'] != _FINAL:
        return None
    users = [m['content'] for m in messages if m['role'] == 'user']
    script = _scripts().get((opening_text(users[0]), *users[1:]))
    if script is None:
        return None
    _, expected = script
    try:
        result = json.loads(messages[-1]['content'], object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        return 'order_format'
    if not isinstance(result, dict) or result.keys() != expected.keys() or any(
            type(v) is not int for v in result.values()):
        return 'order_format'
    if result['合計'] != expected['合計']:
        return 'order_total'
    if result != expected:
        return 'order_person'
    return None


def task_pack(pack, seed=42, variants=1, persona=None):
    if not 1 <= variants <= 64:
        raise ValueError('variants must be between 1 and 64')
    if pack not in ('social', 'orders', 'mixed') or persona and pack == 'orders':
        raise ValueError('Personas apply only to simulated social dialogues')
    if persona is not None and persona not in PROFILES:
        raise ValueError('Unknown persona')
    rng = random.Random(seed)
    profiles = list(PROFILES)
    rng.shuffle(profiles)
    events, orders = list(_EVENTS), list(range(len(_PRODUCTS)))
    rng.shuffle(events)
    rng.shuffle(orders)
    rows = []
    for v in range(variants):
        for j in range(max(len(events), len(orders))):
            if pack != 'orders' and j < len(events):
                key, skill, role, setting, opening, goal, constraints = events[j]
                profile = persona or profiles[(j + v) % len(profiles)]
                ocean = PROFILES[profile][1]
                # Mixed-radix sequence of 3 constraints, 4 moods, 3 styles and 2 openings.
                if v >= 36:
                    opening = '欸，' + opening
                mood = ('有些遲疑', '心情平靜', '有點著急', '充滿期待')[(j + v // 3) % 4]
                constraint = constraints[(seed + j + v) % len(constraints)]
                private = (f'{persona_prompt(profile)}現在{mood}。你的目標是{goal}。'
                           f'對話中途自然透露這件事「{constraint}」。不要說出人物設定或任務說明。')
                family = 'social-' + key
                rows.append(dict(id=f'{family}-{seed}-{profile}-{v}', family_id=family, skill=skill,
                                 character_card=role + _STYLES[(j + v // 12) % len(_STYLES)],
                                 setting=setting + '。', opening=opening, user_goal=private,
                                 profile=profile, ocean=ocean))
            if pack != 'social' and j < len(orders):
                index = orders[j]
                script, _ = _orders(index, (seed + v) % 64)
                rows.append(dict(id=f'order-{index}-{seed}-{v}', family_id=f'order-{index % 4}',
                                 skill='state_tracking', character_card='協助登記的店員，會仔細核對每個人的數量。',
                                 setting=f'顧客一起訂{_PRODUCTS[index]}。', opening=script[0],
                                 order_script=list(script[1:]), user_goal='依序更改訂單，核對最後數量。'))
    return [_scenario(row, i) for i, row in enumerate(rows)]
