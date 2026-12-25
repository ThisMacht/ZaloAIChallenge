"""Safe non-exposing readiness + Hugging Face Hub auth check on an owned Molab Blackwell notebook."""


def _verify_hf_and_node() -> None:
    import json
    import os
    from pathlib import Path

    import dotenv
    import torch

    dotenv.load_dotenv(".env", override=False)
    has_tok = bool(os.environ.get("HF_TOKEN"))
    account = None
    if has_tok:
        from huggingface_hub import HfApi

        info = HfApi(token=os.environ["HF_TOKEN"]).whoami()
        account = info.get("name")

    pack_files = [str(p) for p in [Path("molab_pack_v2.tar"), *Path(".").glob("**/molab_pack_v2.tar")] if p.exists()]
    print(
        json.dumps(
            {
                "cuda": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "pack_found": bool(pack_files),
                "pack_bytes": Path(pack_files[0]).stat().st_size if pack_files else 0,
                "hf_token_present": has_tok,
                "account": account,
            }
        ),
        flush=True,
    )


_verify_hf_and_node()
