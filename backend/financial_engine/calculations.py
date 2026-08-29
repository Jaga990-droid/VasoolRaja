from datetime import date
from decimal import Decimal

def calculate_overdue_days(due_date: date, today: date|None=None) -> int: return max(0, ((today or date.today())-due_date).days)
def calculate_interest(principal: Decimal, annual_rate: Decimal, days: int) -> Decimal: return (principal*annual_rate*Decimal(days)/Decimal('36500')).quantize(Decimal('0.01'))


def sum_decimal_amounts(amounts: list[Decimal]) -> Decimal:
    """Sum already-verified monetary inputs without floating-point arithmetic."""
    return sum(amounts, Decimal('0'))


def calculate_verified_outstanding(
    invoice_amount: Decimal,
    verified_payments: Decimal,
    approved_credits: Decimal,
) -> Decimal:
    """Authoritative receivable formula used after reconciliation decisions."""
    return max(Decimal('0'), invoice_amount - verified_payments - approved_credits)


def calculate_verified_recovery_balance(
    invoice_principal: Decimal,
    verified_payments: Decimal,
    approved_credits: Decimal,
    verified_contractual_deductions: Decimal,
) -> Decimal:
    """Authoritative post-verification principal balance."""
    return max(
        Decimal('0'),
        invoice_principal - verified_payments - approved_credits - verified_contractual_deductions,
    )
