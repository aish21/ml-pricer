from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from app.bb.rendering import product_terminal_state
from app.services.product_registry import get_model_info


router = APIRouter(prefix="/api/bb", tags=["api-bb"])


@router.get("/ping", response_class=PlainTextResponse)
def ping():
    return "OK\nSERVICE=ASHBERRY\n"


@router.get("/model-status", response_class=PlainTextResponse)
def model_status():
    info = get_model_info()
    lines = ["OK"]
    for product in info["products"]:
        if not product.get("enabled_for_bb"):
            continue
        label = product.get("terminal_label") or product["key"].upper()
        # The trailing field was a model-cache state; it stays as "-" so the
        # Java ME client's LABEL=STATE,CACHE parser keeps working.
        lines.append(f"{label}={product_terminal_state(product)},-")
    return "\n".join(lines) + "\n"


@router.get("/products", response_class=PlainTextResponse)
def products():
    info = get_model_info()
    lines = ["OK"]
    for product in info["products"]:
        if not product.get("enabled_for_bb"):
            continue
        lines.append(
            "|".join(
                [
                    product["key"],
                    product["display_name"],
                    product.get("terminal_label") or product["key"].upper(),
                ]
            )
        )
    return "\n".join(lines) + "\n"
