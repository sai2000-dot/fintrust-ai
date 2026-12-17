
from fintrust_ai.reasoning.table_operations import (
    normalize_table_cell,
    execute_table_operation,
)


def main():

    print("=" * 65)
    print("FINTRUST AI - TABLE CELL NORMALIZATION")
    print("=" * 65)

    cells = [
        "13",
        "$ 96838",
        "-2128 ( 2128 )",
        "$ -70 ( 70 )",
        "22% ( 22 % )",
        "67.2% ( 67.2 % )",
        "(250)",
        "$ 1,250,000",
        "100 (200)",
        "N/A",
        "",
    ]

    for cell in cells:

        try:
            result = normalize_table_cell(cell)
            print(f"{cell!r:30} -> {result}")

        except ValueError as error:
            print(f"{cell!r:30} -> ERROR: {error}")

    print("\n" + "=" * 65)
    print("FINTRUST AI - TABLE OPERATIONS")
    print("=" * 65)

    revenue_table = [
        ["", "Q1", "Q2", "Q3", "Q4"],
        [
            "2016",
            "22% ( 22 % )",
            "26% ( 26 % )",
            "26% ( 26 % )",
            "26% ( 26 % )",
        ],
    ]

    balance_table = [
        ["", "2017", "2016", "2015"],
        [
            "beginning balance",
            "$ 96838",
            "$ 98966",
            "$ 85207",
        ],
    ]

    cash_flow_table = [
        ["", "2013", "2012", "2011"],
        [
            "cash flows on retained interests",
            "$ 249",
            "$ 389",
            "$ 569",
        ],
    ]

    currency_table = [
        ["", "2008", "2007", "2006"],
        [
            "cumulative foreign currency translation",
            "59",
            "70",
            "19",
        ],
    ]

    volatility_table = [
        ["", "2009", "2008", "2007"],
        [
            "expected volatility",
            "67.2% ( 67.2 % )",
            "45.2% ( 45.2 % )",
            "39.8% ( 39.8 % )",
        ],
    ]

    examples = [
        ("table_average", "2016", revenue_table),
        (
            "table_average",
            "beginning balance",
            balance_table,
        ),
        (
            "table_sum",
            "cash flows on retained interests",
            cash_flow_table,
        ),
        (
            "table_max",
            "cumulative foreign currency translation",
            currency_table,
        ),
        (
            "table_min",
            "expected volatility",
            volatility_table,
        ),
        (
            "table_max",
            "expected volatility",
            volatility_table,
        ),
        ("table_sum", "missing row", revenue_table),
        ("table_sum", "2016", []),
    ]

    for operation, row_name, table in examples:

        print(f"\n{operation}({row_name}, none)")

        try:
            result = execute_table_operation(
                operation,
                row_name,
                table,
            )

            print(f"Result: {result}")

        except ValueError as error:
            print(f"ERROR: {error}")


if __name__ == "__main__":
    main()
