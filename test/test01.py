"""用于演示单元测试生成 Agent 的示例业务代码。

场景：电商订单金额计算。该文件可以直接上传到 Gradio 的
“单元测试 Agent” Tab，让 Agent 自动分析并生成 pytest。
"""

from __future__ import annotations


VIP_DISCOUNT = {
    "normal": 1.0,
    "silver": 0.95,
    "gold": 0.9,
    "platinum": 0.85,
}


def calculate_order_total(
    unit_price: float,
    quantity: int,
    user_level: str = "normal",
    coupon: float = 0.0,
) -> float:
    """计算订单最终支付金额。

    规则：
    - 单价必须大于等于 0。
    - 数量必须大于 0。
    - 会员等级只支持 normal/silver/gold/platinum。
    - 优惠券金额不能为负数，且不能超过折扣后的订单金额。
    """

    if unit_price < 0:
        raise ValueError("unit_price must be greater than or equal to 0")
    if quantity <= 0:
        raise ValueError("quantity must be greater than 0")
    if user_level not in VIP_DISCOUNT:
        raise ValueError(f"unsupported user level: {user_level}")
    if coupon < 0:
        raise ValueError("coupon must be greater than or equal to 0")

    subtotal = unit_price * quantity
    discounted_total = subtotal * VIP_DISCOUNT[user_level]

    if coupon > discounted_total:
        raise ValueError("coupon cannot exceed discounted total")

    return round(discounted_total - coupon, 2)


def classify_order(total_amount: float) -> str:
    """按订单金额分层，用于后续运营分析。"""

    if total_amount < 0:
        raise ValueError("total_amount must be greater than or equal to 0")
    if total_amount == 0:
        return "free"
    if total_amount < 100:
        return "small"
    if total_amount < 500:
        return "medium"
    return "large"


def build_order_summary(order_id: str, total_amount: float, paid: bool) -> dict:
    """构造订单摘要，模拟业务接口返回结构。"""

    if not order_id:
        raise ValueError("order_id is required")

    return {
        "order_id": order_id,
        "total_amount": round(total_amount, 2),
        "order_level": classify_order(total_amount),
        "status": "paid" if paid else "pending",
    }

#测试案例：重点测试订单金额计算、会员折扣、优惠券边界、异常输入和订单分层逻辑