import baostock as bs
import pandas as pd

# 登陆系统
lg = bs.login()
# 显示登陆返回信息
print(f'login respond error_code:{lg.error_code}')
print(f'login respond  error_msg:{lg.error_msg}')

# 获取存款准备金率
rs = bs.query_required_reserve_ratio_data(start_date="2010-01-01", end_date="2015-12-31")
print(f'query_required_reserve_ratio_data respond error_code:{rs.error_code}')
print(f'query_required_reserve_ratio_data respond  error_msg:{rs.error_msg}')

# 打印结果集
data_list = []
while (rs.error_code == '0') & rs.next():
    # 获取一条记录，将记录合并在一起
    data_list.append(rs.get_row_data())
result = pd.DataFrame(data_list, columns=rs.fields)
# 结果集输出到csv文件
print(result)

# 登出系统
bs.logout()