"""内置行业档案。新增一个行业就在这里加一个模块，然后在 __init__ 的 BUILTIN 里登记。"""

from core.industry.builtin import apparel, beauty, digital, food, general

BUILTIN = {
    "apparel": apparel.build,
    "food": food.build,
    "beauty": beauty.build,
    "digital": digital.build,
    "general": general.build,
}

#: 识别不出来时用它
FALLBACK_KEY = "general"
