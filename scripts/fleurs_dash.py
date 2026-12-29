"""Dashboard speech languages that FLEURS actually covers.

Keep the old 8-way LID and 4-direction S2TT files unchanged. New configs
use this intersection only: 32 of the 38 dashboard speech languages.
Missing from FLEURS: 闽南语, 客家话, 维吾尔语, 藏语, 壮语, 土库曼语.
"""

# config, iso, English name, Chinese name, aliases used by LID scoring
LANGS = [
    ("en_us", "en", "English", "英语", ("english", "英语", "英文", "en")),
    ("cmn_hans_cn", "zh", "Chinese", "中文", ("chinese", "mandarin", "中文", "汉语", "普通话", "zh", "cmn")),
    ("ja_jp", "ja", "Japanese", "日语", ("japanese", "日语", "日文", "ja")),
    ("yue_hant_hk", "yue", "Cantonese", "粤语", ("cantonese", "粤语", "广东话", "yue")),
    ("de_de", "de", "German", "德语", ("german", "德语", "德文", "de")),
    ("fr_fr", "fr", "French", "法语", ("french", "法语", "法文", "fr")),
    ("it_it", "it", "Italian", "意大利语", ("italian", "意大利语", "it")),
    ("es_419", "es", "Spanish", "西班牙语", ("spanish", "西班牙语", "es")),
    ("pt_br", "pt", "Portuguese", "葡萄牙语", ("portuguese", "葡萄牙语", "pt")),
    ("ru_ru", "ru", "Russian", "俄语", ("russian", "俄语", "俄文", "ru")),
    ("ar_eg", "ar", "Arabic", "阿拉伯语", ("arabic", "阿拉伯语", "ar")),
    ("he_il", "he", "Hebrew", "希伯来语", ("hebrew", "希伯来语", "he")),
    ("tr_tr", "tr", "Turkish", "土耳其语", ("turkish", "土耳其语", "tr")),
    ("fa_ir", "fa", "Persian", "波斯语", ("persian", "farsi", "波斯语", "fa")),
    ("hi_in", "hi", "Hindi", "印地语", ("hindi", "印地语", "hi")),
    ("bn_in", "bn", "Bengali", "孟加拉语", ("bengali", "bangla", "孟加拉语", "bn")),
    ("ur_pk", "ur", "Urdu", "乌尔都语", ("urdu", "乌尔都语", "ur")),
    ("th_th", "th", "Thai", "泰语", ("thai", "泰语", "th")),
    ("vi_vn", "vi", "Vietnamese", "越南语", ("vietnamese", "越南语", "vi")),
    ("id_id", "id", "Indonesian", "印度尼西亚语", ("indonesian", "印度尼西亚语", "印尼语", "id")),
    ("ms_my", "ms", "Malay", "马来语", ("malay", "马来语", "ms")),
    ("fil_ph", "fil", "Filipino", "菲律宾语", ("filipino", "tagalog", "菲律宾语", "fil", "tl")),
    ("my_mm", "my", "Burmese", "缅甸语", ("burmese", "myanmar", "缅甸语", "my")),
    ("km_kh", "km", "Khmer", "高棉语", ("khmer", "cambodian", "高棉语", "km")),
    ("lo_la", "lo", "Lao", "老挝语", ("lao", "laotian", "老挝语", "lo")),
    ("mn_mn", "mn", "Mongolian", "蒙古语", ("mongolian", "蒙古语", "mn")),
    ("kk_kz", "kk", "Kazakh", "哈萨克语", ("kazakh", "哈萨克语", "kk")),
    ("uz_uz", "uz", "Uzbek", "乌兹别克语", ("uzbek", "乌兹别克语", "uz")),
    ("ky_kg", "ky", "Kyrgyz", "吉尔吉斯语", ("kyrgyz", "kirghiz", "吉尔吉斯语", "ky")),
    ("tg_tj", "tg", "Tajik", "塔吉克语", ("tajik", "塔吉克语", "tg")),
    ("ps_af", "ps", "Pashto", "普什图语", ("pashto", "pushto", "普什图语", "ps")),
    ("ckb_iq", "ckb", "Kurdish", "库尔德语", ("kurdish", "central kurdish", "sorani", "库尔德语", "ckb")),
]

MISSING = ("闽南语", "客家话", "维吾尔语", "藏语", "壮语", "土库曼语")
CER_LANGS = {"zh", "yue", "ja", "th", "lo", "km", "my"}


def by_config():
    return {row[0]: row for row in LANGS}


def by_iso():
    return {row[1]: row for row in LANGS}


def configs():
    return [row[0] for row in LANGS]
