# 多支路卷积制品的边界等价与局部回退

kernel 顺序 OC、IC_per_group、Y、X，未反转。padding 依次上、下、左、右。edge_mode 支持 zero、reflect、bias-zero，最后一种表示输入仿射后框外值仍固定为零，不能将输入前偏置补到框外。输出坐标绑定输入原点和 stride。branches 记录输入 ROI（半开）、支路组与输入输出顺序、weights。bn_lab 的统计值按通道给出，未冻结时为运行输入，不能固化。许可形状是 height/width 的闭整数区间。 bn_lab 行按通道，列为均值、方差、斜率、偏移，eps=1e-5。ROI 是允许输出的全局半开范围，范围外该支路为零。  几何写在 geometry：空间支路按输入仿射再扩边及互相关，cross 与 identity 无输入仿射。unfreeze 以后此仿射使用每次 infer 请求带来的当前统计。infer 的第三项存在时为采用与 bn_lab 相同布局的统计张量。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。
