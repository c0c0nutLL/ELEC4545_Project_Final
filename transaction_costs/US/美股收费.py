# 美股收费程序
# 费率来源：富途证券（香港）帮助中心「美股收费」
# 核对日期：2026-05-02


def round_fee(fee):
    return round(fee + 1e-12, 2)


def YongJin(Num, tot=None):
    # 股票/ETF 佣金：0.0049 美元/股，每笔订单最低 0.99 美元。
    # 富途规则：佣金最多收取交易金额的 0.5%，若与最低收费冲突，以最低收费为准。
    fee = Num * 0.0049
    if tot is not None:
        fee = min(fee, tot * 0.005)
    if fee < 0.99:
        fee = 0.99
    return round_fee(fee)


def PlatformFee(combo, num, Num, tot=None):
    # 股票/ETF 平台使用费。combo=1 固定式；combo=2 阶梯式，num 为当月累计交易股数。
    if combo == 1:
        fee = 0.005
    elif combo == 2:
        if num <= 500:
            fee = 0.01
        elif num <= 1000:
            fee = 0.008
        elif num <= 5000:
            fee = 0.007
        elif num <= 10000:
            fee = 0.006
        elif num <= 50000:
            fee = 0.0055
        elif num <= 200000:
            fee = 0.005
        elif num <= 500000:
            fee = 0.0045
        elif num <= 1000000:
            fee = 0.004
        elif num <= 5000000:
            fee = 0.0035
        else:
            fee = 0.003
    else:
        raise ValueError("收费套餐只能是 1 或 2")

    fee *= Num
    if tot is not None:
        fee = min(fee, tot * 0.005)
    if fee < 1:
        fee = 1
    return round_fee(fee)


def JiaoShou(Num):
    # 交收费：0.003 美元/股
    return round_fee(0.003 * Num)


def ZhengJianFee(tot):
    # 证监会规费：仅卖出收取，0.0000206 * 交易金额，每次成交最低 0.01 美元
    fee = 0.0000206 * tot
    if fee < 0.01:
        fee = 0.01
    return round_fee(fee)


def TradeActFee(Num):
    # 股票/ETF 交易活动费：仅卖出收取，0.000195 美元/股，最低 0.01，最高 9.79
    fee = 0.000195 * Num
    if fee < 0.01:
        fee = 0.01
    elif fee > 9.79:
        fee = 9.79
    return round_fee(fee)


def CatFee(Num, is_otc=False):
    # 综合审计跟踪监管费：NMS 股票、OTC 股票均为 0.00 美元/股
    return 0


def QiQuanYong(Num, price=None):
    # 美股及指数期权佣金：期权金 > 0.1 美元收 0.65/张，否则 0.15/张；每笔订单最低 1.99
    per_contract = 0.65
    if price is not None and price <= 0.1:
        per_contract = 0.15
    fee = per_contract * Num
    if fee < 1.99:
        fee = 1.99
    return round_fee(fee)


def QiQuanPlatformFee(combo, num, Num):
    # 期权平台使用费。combo=1 固定式；combo=2 阶梯式，num 为当月累计张数。
    if combo == 1:
        fee = 0.3
    elif combo == 2:
        if num <= 50:
            fee = 0.6
        elif num <= 100:
            fee = 0.5
        elif num <= 500:
            fee = 0.4
        elif num <= 1000:
            fee = 0.35
        elif num <= 5000:
            fee = 0.3
        elif num <= 10000:
            fee = 0.25
        elif num <= 20000:
            fee = 0.2
        elif num <= 30000:
            fee = 0.15
        elif num <= 50000:
            fee = 0.1
        else:
            fee = 0.05
    else:
        raise ValueError("收费套餐只能是 1 或 2")
    return round_fee(fee * Num)


def QiQuanTradeAct(Num, is_index_option=False):
    # 期权交易活动费：仅卖出收取。股票期权 0.00329/张，指数期权 0。
    if is_index_option:
        return 0
    fee = 0.00329 * Num
    if fee < 0.01:
        fee = 0.01
    return round_fee(fee)


def QiQuanJianGuan(Num):
    # 期权监管费：0.013 美元/张
    return round_fee(0.013 * Num)


def QiQuanQingSuan(Num):
    # 期权清算费：0.02 美元/张，每次成交最高 55 美元
    fee = 0.02 * Num
    if fee > 55:
        fee = 55
    return round_fee(fee)


def QiQuanJiaoShou(Num):
    # 期权交收费：0.18 美元/张
    return round_fee(0.18 * Num)


def QiQuanCatFee(Num):
    # 期权综合审计跟踪监管费：0.00 美元/张
    return 0


def stock_fee(num, tot, bos, combo=1, monthly_volume=1, is_otc=False):
    fee = YongJin(num, tot) + PlatformFee(combo, monthly_volume, num, tot) + JiaoShou(num) + CatFee(num, is_otc)
    if bos == 2:
        fee += ZhengJianFee(tot) + TradeActFee(num)
    return round_fee(fee)


def option_fee(num, tot, bos, price=None, combo=1, monthly_contracts=1, is_index_option=False):
    fee = (
        QiQuanPlatformFee(combo, monthly_contracts, num)
        + QiQuanYong(num, price)
        + QiQuanJianGuan(num)
        + QiQuanQingSuan(num)
        + QiQuanJiaoShou(num)
        + QiQuanCatFee(num)
    )
    if bos == 2:
        fee += ZhengJianFee(tot) + QiQuanTradeAct(num, is_index_option)
    return round_fee(fee)


def main():
    global TotalCharge
    TotalCharge = 0
    while True:
        combo = 1
        TradeType = input("美股股票为1，ETF为2，期权为3，结束为e，查看总费用为t：")
        if TradeType == "e":
            break
        if TradeType == "t":
            print(TotalCharge)
            continue

        TradeType = int(TradeType)
        BOS = input("买入为1，卖出为2，结束本次循环为c，结束为e：")
        if BOS == "c":
            continue
        if BOS == "e":
            break
        BOS = int(BOS)

        if TradeType in (1, 2):
            Price = float(input("股价："))
            Num = int(input("买卖股数："))
            IsOTC = int(input("是否OTC股票？否为0，是为1：")) == 1
            tot = Price * Num
            fee = stock_fee(Num, tot, BOS, combo, 1, IsOTC)
        elif TradeType == 3:
            Price = float(input("期权价格："))
            Num = int(input("买卖张数："))
            IsIndexOption = int(input("是否指数期权？否为0，是为1：")) == 1
            tot = Price * 100 * Num
            fee = option_fee(Num, tot, BOS, Price, combo, 1, IsIndexOption)
        else:
            print("交易类型无效")
            continue

        print("买入/卖出金额", tot)
        print("手续费", round_fee(fee))

        if TradeType in (1, 2):
            print("佣金", YongJin(Num, tot))
            print("平台费", PlatformFee(combo, 1, Num, tot))
            print("交收费", JiaoShou(Num))
            print("综合审计跟踪监管费", CatFee(Num, IsOTC))
        if TradeType == 3:
            print("期权平台费", QiQuanPlatformFee(combo, 1, Num))
            print("期权佣金", QiQuanYong(Num, Price))
            print("期权监管费", QiQuanJianGuan(Num))
            print("期权清算费", QiQuanQingSuan(Num))
            print("期权交收费", QiQuanJiaoShou(Num))
            print("期权综合审计跟踪监管费", QiQuanCatFee(Num))
        if BOS == 2:
            print("证监会规费", ZhengJianFee(tot))
            if TradeType == 3:
                print("期权交易活动费", QiQuanTradeAct(Num, IsIndexOption))
            else:
                print("交易活动费", TradeActFee(Num))
        TotalCharge = TotalCharge + fee


if __name__ == "__main__":
    main()
