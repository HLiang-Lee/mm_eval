"""Download only the FLEURS test parquet files used by the dashboard slice."""
import os
import sys
import time

from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

paths.apply_runtime_env()

LANGS = [
    "en_us", "cmn_hans_cn", "ja_jp", "yue_hant_hk", "de_de", "fr_fr", "it_it", "es_419",
    "pt_br", "ru_ru", "ar_eg", "he_il", "tr_tr", "fa_ir", "hi_in", "bn_in", "ur_pk",
    "th_th", "vi_vn", "id_id", "ms_my", "fil_ph", "my_mm", "km_kh", "lo_la", "mn_mn",
    "kk_kz", "uz_uz", "ky_kg", "tg_tj", "ps_af", "ckb_iq",
]


def main():
    for name in LANGS:
        remote = f"parquet-data/{name}/test-00000-of-00001.parquet"
        last = None
        for attempt in range(6):
            try:
                path = hf_hub_download("google/fleurs", remote, repo_type="dataset")
                print("OK", name, os.path.getsize(path), path, flush=True)
                last = None
                break
            except Exception as exc:
                last = exc
                print("RETRY", name, attempt, type(exc).__name__, exc, flush=True)
                time.sleep(8 * (attempt + 1))
        if last is not None:
            print("FAIL", name, last, flush=True)
    print("FETCH_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
