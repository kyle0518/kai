"""Conservative shared script diagnostics, not a language classifier or converter."""
import re

HAN = re.compile(r'[㐀-䶿一-鿿]')
# Avoid ambiguous forms such as 台, 里, 后, 于, 系 and 着. Do not rewrite quoted text.
SIMPLIFIED = frozenset(
    '这说来们时国学发为过对经还会书长动门话间两实电问题业应点东开见当从种万进观样'
    '现体车运与战区广风网爱头边变听让图乐转传场语无权质历产选团线总节规议计气数关'
    '处组织务员写马龙纪专业导达报认读亲论济价钱较岁县设欢办结构条单击测机录剧湾'
    '华冈铁买卖声简众汉验态习络艺术随杂园远调满个乱记连讲称严标际楼类军师吗难张属'
    '层级岛证轻带宽编灯厂馆欢补压择传乡资试细请领队环顾旧丰项医阴阳软键盘脑显'
    '猫愿觉别刚怀该没举谢错帮寻礼颜饭饮险换'
)
