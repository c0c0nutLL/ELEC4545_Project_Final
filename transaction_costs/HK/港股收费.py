# 港股收费程序
# 费率来源：富途证券（香港）帮助中心「港股收费」
# 核对日期：2026-05-02

from math import ceil


def round_fee(fee):
    return round(fee + 1e-12, 2)


def YongJin(tot):
    # 佣金：0.03% * 交易金额，每笔订单最低 3 港元
    fee = tot * 0.0003
    if fee < 3:
        fee = 3
    return round_fee(fee)


def PlatformFee(combo, num):
    # 平台使用费。combo=1 固定式；combo=2 阶梯式，num 为当月累计订单数。
    if combo == 1:
        return 15

    if num <= 5:
        fee = 30
    elif num <= 20:
        fee = 15
    elif num <= 50:
        fee = 10
    elif num <= 100:
        fee = 9
    elif num <= 500:
        fee = 8
    elif num <= 1000:
        fee = 7
    elif num <= 2000:
        fee = 6
    elif num <= 3000:
        fee = 5
    elif num <= 4000:
        fee = 4
    elif num <= 5000:
        fee = 3
    elif num <= 6000:
        fee = 2
    else:
        fee = 1
    return fee


def JiaoShou(tot):
    # 交收费：0.0042% * 成交金额
    return round_fee(0.000042 * tot)


def YinHua(tot):
    # 印花税：0.1% * 成交金额，不足 1 港元作 1 港元计
    return round_fee(ceil(0.001 * tot))


def TradeFee(tot):
    # 交易费：0.00565% * 成交金额，每次成交最低 0.01 港元
    fee = 0.0000565 * tot
    if fee < 0.01:
        fee = 0.01
    return round_fee(fee)


def ZhengJianFee(tot):
    # 证监会交易征费：0.0027% * 成交金额，每次成交最低 0.01 港元
    fee = 0.000027 * tot
    if fee < 0.01:
        fee = 0.01
    return round_fee(fee)


def CaiWuFee(tot):
    # 财务汇报局交易征费：0.00015% * 成交金额
    return round_fee(0.0000015 * tot)


def QiQuanYong(tot):
    # 港股期权佣金：0.2% * 交易金额，每笔订单最低 3 港元
    fee = 0.002 * tot
    if fee < 3:
        fee = 3
    return round_fee(fee)


def QiQuanSystemFee(price, kind, num):
    # 港股期权交易系统使用费。单张期权价格为 0.01 港元时免收。
    if price == 0.01:
        return 0
    if kind == 1:
        return round_fee(num * 3)
    if kind == 2:
        return round_fee(num * 1)
    if kind == 3:
        return round_fee(num * 0.5)
    raise ValueError("期权类别只能是 1、2、3")


def stock_fee(trade_type, tot, combo=1, order_count=1):
    fee = (
        YongJin(tot)
        + PlatformFee(combo, order_count)
        + JiaoShou(tot)
        + TradeFee(tot)
        + ZhengJianFee(tot)
        + CaiWuFee(tot)
    )
    if trade_type == 1:
        fee += YinHua(tot)
    return round_fee(fee)


def option_fee(price, num, kind=1, combo=1, order_count=1):
    tot = price * num
    return round_fee(
        QiQuanYong(tot)
        + PlatformFee(combo, order_count)
        + QiQuanSystemFee(price, kind, num)
    )


def HuiBen(TradeType, Price, Num, PerHand, tot, fee):
    if TradeType == 4:
        PerHand = 10000
    elif TradeType == 3:
        PerHand = 1
    HBJ = (tot + fee * 2.1) / (Num * PerHand)
    return round(HBJ, 3)


def main():
    global TotalCharge
    TotalCharge = 0
    FeeSet = 1
    ReturnSet = 1
    while True:
        combo = 1
        TradeType = input("港股股票为1，ETF为2，期权为3，窝轮牛熊为4，结束为e，查看总费用为t，设置为s：")
        if TradeType == "e":
            break
        if TradeType == "t":
            print(TotalCharge)
            continue
        if TradeType == "s":
            FeeSet = int(input("手续费详情：1展示，0不展示："))
            ReturnSet = int(input("回本设置：1展示，0不展示："))
            continue

        BoS = int(input("买入是1，卖出是0："))
        TradeType = int(TradeType)

        if TradeType in (1, 2, 4):
            Price = float(input("股价："))
            Num = int(input("买卖手数："))
            PerHand = 10000 if TradeType == 4 else int(input("每手股数："))
            tot = Price * PerHand * Num
            fee = stock_fee(TradeType, tot, combo, 1)
        elif TradeType == 3:
            Price = float(input("期权价格："))
            Num = int(input("买卖张数："))
            Kind = int(input("期权类别（1、2、3）："))
            PerHand = 1
            tot = Price * Num
            fee = option_fee(Price, Num, Kind, combo, 1)
        else:
            print("交易类型无效")
            continue

        print("手续费", round_fee(fee))
        print("买入/卖出金额", tot)

        if FeeSet == 1:
            if TradeType in (1, 2, 4):
                print("佣金", YongJin(tot))
                print("平台费", PlatformFee(combo, 1))
                print("交收费", JiaoShou(tot))
                print("交易费", TradeFee(tot))
                print("证监会交易征费", ZhengJianFee(tot))
                print("财务汇报局交易征费", CaiWuFee(tot))
                if TradeType == 1:
                    print("印花税", YinHua(tot))
            if TradeType == 3:
                print("期权佣金", QiQuanYong(tot))
                print("平台费", PlatformFee(combo, 1))
                print("期权交易系统使用费", QiQuanSystemFee(Price, Kind, Num))

        if ReturnSet == 1 and BoS == 1:
            print("回本的价格为：", HuiBen(TradeType, Price, Num, PerHand, tot, fee))
        TotalCharge = TotalCharge + fee


if __name__ == "__main__":
    main()
