from datetime import date
from decimal import Decimal

from financial_engine.calculations import (
    calculate_interest,
    calculate_overdue_days,
    calculate_verified_outstanding,
)


def test_reconciliation_uses_only_preverified_amounts():
    assert calculate_verified_outstanding(
        Decimal('500000'), Decimal('300000'), Decimal('50000')
    ) == Decimal('150000')


def test_overdue_and_interest():
    assert calculate_overdue_days(date(2025,1,1),date(2025,1,11))==10
    assert calculate_interest(Decimal('100000'),Decimal('18'),10)==Decimal('493.15')
