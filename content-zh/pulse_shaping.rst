.. _pulse-shaping-chapter:

#######################
脉冲整形
#######################

.. raw:: html
   :file: includes/navigation.html

在本章中我们将介绍脉冲整形（Pulse Shaping），符号间干扰（Inter-Symbol-Interference, ISI），匹配滤波器（Matched Filter）和升余弦滤波器（Raised-Cosine Filter）。
最后我们将使用 Python 为 BPSK 符号添加脉冲整形。
你可以把本章节视为滤波器章节的后续章节，在此我们将深入讨论脉冲整形。

**********************************
符号间干扰（ISI）
**********************************

在 :ref:`filters-chapter` 章节中，我们学习到了方块形状的符号/脉冲会占用相当宽的频谱，我们可以通过"整形"我们的脉冲来大大减少使用的频谱。然而，你不能使用任何低通滤波器，否则可能会出现符号间干扰（Inter-Symbol-Interference，ISI），即符号相互干扰。

当我们传输数字符号时，我们是连续地逐个传输它们的（而不是在符号之间等待一段时间）。当你施加脉冲整形滤波器时，它会在时域中拉长脉冲（以便在频域中压缩），从而导致相邻符号彼此重叠。只要你的脉冲整形滤波器满足以下准则，这种重叠就不会有问题：除了其中一个脉冲之外，所有脉冲在符号周期 :math:`T` 的每一个整数倍处的叠加值必须为零。通过下面这幅图可以最直观地理解这个概念：

.. image:: images/pulse_train_zh.svg
   :align: center
   :target: ../_images/pulse_train_zh.svg
   :alt: 由一连串 sinc 脉冲组成的脉冲序列。

如图所示，在 :math:`T` 的每一个整数倍处，只有一个脉冲存在峰值，而其余所有脉冲的值都为 0（它们穿过了 x 轴）。当接收机对信号进行采样时，它恰好在完美的时刻（即脉冲的峰值处）进行采样，这意味着只有那个时间点才真正重要。通常，接收机中会有一个符号同步模块来确保在峰值处对符号进行采样。

**********************************
匹配滤波器
**********************************

在无线通信中，我们使用的一个技巧叫做匹配滤波（Matched Filtering）。要理解匹配滤波，你首先需要理解以下两点：

1. 上面讨论的那些脉冲只需要在 *接收端* 采样之前完美对齐即可。在那之前，即使存在 ISI 也没关系，也就是说，信号可以带着 ISI 在空中传播，这是完全没问题的。

2. 我们希望在发射机中使用低通滤波器来减少信号占用的频谱。但接收机同样需要一个低通滤波器来尽可能消除信号旁边的噪声/干扰。因此，我们在发射机（Tx）端有一个低通滤波器，在接收机（Rx）端也有一个低通滤波器，而采样发生在这两个滤波器（以及无线信道的影响）之后。

在现代通信中，我们会将脉冲整形滤波器均等地拆分到 Tx 和 Rx 两端。虽然它们 *不一定* 非得是相同的滤波器，但从理论上讲，在 AWGN 环境下最大化 SNR 的最优线性滤波器就是在 Tx 和 Rx 使用 *相同* 的滤波器。这种策略被称为 "匹配滤波器" 的概念。

另一种理解匹配滤波器的方式是：接收机将接收到的信号与已知的模板信号进行相关运算。这里的模板信号本质上就是发射机发送的脉冲，与施加在其上的相位/幅度偏移无关。回忆一下，滤波是通过卷积来完成的，而卷积基本上就是相关运算（事实上，当模板是对称的时候，它们在数学上是完全等价的）。将接收信号与模板进行相关运算，能让我们最大限度地恢复所发送的内容，这也是为什么它在理论上是最优的。打个比方，想象一个图像识别系统，它使用一个人脸模板并通过 2D 相关运算来寻找人脸：

.. image:: ../_images/face_template.png
   :scale: 70 %
   :align: center
   :alt: 通过二维相关运算，在图像中寻找与模板匹配的人脸。

**********************************
将滤波器拆分为两半
**********************************

我们具体要怎么把一个滤波器拆成两半呢？卷积运算具有结合律，即：

.. math::
 (f * g) * h = f * (g * h)

假设 :math:`f` 是我们的输入信号，而 :math:`g` 和 :math:`h` 是两个滤波器。先用 :math:`g` 滤波 :math:`f` ，再用 :math:`h` 滤波，等效于使用一个为 :math:`g * h` 的滤波器进行滤波。

另外，回忆一下时域卷积等于频域相乘：

.. math::
 g(t) * h(t) \leftrightarrow G(f)H(f)

要将一个滤波器拆分为两半，你可以对其频率响应取平方根。

.. math::
 X(f) = X_H(f) X_H(f) \quad \mathrm{where} \quad X_H(f) = \sqrt{X(f)}

下图展示了一个简化的发射和接收链路图。其中升余弦（RC）滤波器被拆分为两个根升余弦（RRC）滤波器：发射端的一个是脉冲整形滤波器，接收端的一个是匹配滤波器。它们共同作用，使得解调器处的脉冲看起来就像经过了单个 RC 滤波器进行脉冲整形一样。

.. image:: images/splitting_rc_filter_zh.svg
   :align: center
   :target: ../_images/splitting_rc_filter_zh.svg
   :alt: 将升余弦（RC）滤波器拆分成两个根升余弦（RRC）滤波器，发射端和接收端各用一个。

**********************************
具体的脉冲整形滤波器
**********************************

我们已经知道我们需要做到：

1. 设计一个能降低信号带宽（以减少频谱占用）的滤波器，同时要求在每个符号间隔处，除了一个脉冲之外，其余脉冲的叠加值均为零。

2. 将该滤波器拆分为两半，一半放在 Tx，另一半放在 Rx。

让我们来看看一些常用的脉冲整形滤波器。

升余弦滤波器
#########################

最常用的脉冲整形滤波器似乎是 "升余弦" 滤波器。它是一个很好的低通滤波器，能够限制信号占用的带宽，同时它还具有在 :math:`T` 的整数倍处求和为零的特性：

.. image:: images/raised_cosine_zh.svg
   :align: center
   :target: ../_images/raised_cosine_zh.svg
   :alt: 不同滚降因子下，升余弦滤波器的脉冲响应。

请注意，上图是时域图，描绘的是滤波器的脉冲响应。参数 :math:`\beta` 是升余弦滤波器唯一的参数，它决定了滤波器在时域中衰减到零的速度，而这与其在频域中衰减的速度成反比：

.. image:: images/raised_cosine_freq_zh.svg
   :align: center
   :target: ../_images/raised_cosine_freq_zh.svg
   :alt: 不同滚降因子下，升余弦滤波器的频率响应。

之所以称之为升余弦滤波器，是因为当 :math:`\beta = 1` 时，其频域响应是一个半周期的余弦波，被抬升到 x 轴上。

升余弦滤波器的脉冲响应的数学表达式为：

.. math::
 h(t) = \mathrm{sinc}\left( \frac{t}{T} \right) \frac{\cos\left(\frac{\pi\beta t}{T}\right)}{1 - \left( \frac{2 \beta t}{T}   \right)^2}

关于 :math:`\mathrm{sinc}()` 函数的更多信息可以参阅 `这里 <https://en.wikipedia.org/wiki/Sinc_function>`_ 。你可能在其他地方看到包含 :math:`\frac{1}{T}` 缩放因子的公式；这个因子使滤波器具有单位增益，即输出信号的功率与输入信号相同（这是设计滤波器时的常见做法）。然而，我们要将其应用于由符号组成的脉冲序列（例如 1 和 -1），我们不希望这些符号的幅度在脉冲整形后发生变化，因此我们省略了这个缩放因子。当我们深入到 Python 示例并绘制输出时，这一点会更加清晰。

记住：我们要将这个滤波器均等地拆分到 Tx 和 Rx。接下来介绍根升余弦（RRC）滤波器！

根升余弦滤波器
#########################

根升余弦（Root Raised-Cosine，RRC）滤波器才是我们实际在 Tx 和 Rx 中实现的滤波器。正如前文所述，两者组合起来就构成了一个完整的升余弦滤波器。因为将滤波器拆分为两半涉及到频域上的开平方运算，所以脉冲响应看起来会稍微复杂一些：

.. image:: images/rrc_filter_zh.svg
   :scale: 70 %
   :align: center
   :alt: 根升余弦滤波器的脉冲响应表达式。

好在这是一个非常常用的滤波器，有大量现成的实现可以使用，包括 `Python 实现 <https://commpy.readthedocs.io/en/latest/generated/commpy.filters.rrcosfilter.html>`_ 。

其他脉冲整形滤波器
###########################

其他滤波器包括高斯滤波器（Gaussian Filter），其脉冲响应类似高斯函数。还有 sinc 滤波器，它等效于 :math:`\beta = 0` 时的升余弦滤波器。sinc 滤波器更接近理想滤波器，即它能够在几乎没有过渡区域的情况下消除不需要的频率。

**********************************
滚降因子
**********************************

让我们仔细研究一下参数 :math:`\beta` 。它是一个介于 0 到 1 之间的数值，称为 "滚降因子（Roll-off Factor）"，有时也被称为 "过量带宽（Excess Bandwidth）"。它决定了滤波器在时域中衰减到零的速度。回忆一下，要用作滤波器，脉冲响应必须在两侧衰减到零：

.. image:: images/rrc_rolloff_zh.svg
   :align: center
   :target: ../_images/rrc_rolloff_zh.svg
   :alt: 滚降因子越小，升余弦滤波器的脉冲响应衰减得越慢。

:math:`\beta` 越小，所需的滤波器抽头数就越多。当 :math:`\beta = 0` 时，脉冲响应永远不会完全衰减到零，因此我们试图将 :math:`\beta` 设置得尽可能低，同时又不会引发其他问题。滚降因子越低，对于给定的符号速率，我们能够在频率上把信号压缩得越紧凑，这一点始终很重要。

一个常用的公式用于估算给定符号速率和滚降因子下的带宽（单位为 Hz）：

.. math::
    \mathrm{BW} = R_S(\beta + 1)

:math:`R_S` 是符号速率（单位为 Hz）。在无线通信中，我们通常选择 0.2 到 0.5 之间的滚降因子。作为经验法则，一个使用符号速率 :math:`R_S` 的数字信号将占用略多于 :math:`R_S` 的频谱，这里包括正频率和负频率部分。一旦我们将信号上变频并发射出去，两侧的频谱都很重要。如果我们以每秒 100 万个符号（MSps）的速率传输 QPSK 信号，它将占用大约 1.3 MHz 的频谱。数据速率将是 2 Mbps（回忆一下 QPSK 每个符号携带 2 比特），其中包括信道编码和帧头等开销。

**********************************
Python 练习
**********************************

作为 Python 练习，让我们来对一些脉冲进行滤波和整形。我们将使用 BPSK 符号，因为它更容易可视化——在脉冲整形步骤之前，BPSK 就是传输 1 或 -1，其 "Q" 分量等于零。由于 Q 为零，我们只需绘制 I 分量即可，这样看起来更简单。

在这个仿真中，我们将每个符号的采样点数（Samples per Symbol，简称 sps）设为 8。我们不使用看起来像方波的 1 和 -1 信号，而是使用由脉冲（冲激）组成的脉冲序列。当你把一个脉冲通过滤波器时，输出就是脉冲响应（这也是 "脉冲响应" 这个名称的由来）。因此，如果你想要一系列脉冲，就应该使用中间填充零的冲激序列，从而避免产生方形脉冲。

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy import signal

    num_symbols = 10
    sps = 8 # 每个符号的采样点数

    bits = np.random.randint(0, 2, num_symbols) # 我们要传输的数据，即一串 1 和 0

    x = np.array([])
    for bit in bits:
        pulse = np.zeros(sps)
        pulse[0] = bit*2-1 # 把第一个采样点设为 1 或 -1
        x = np.concatenate((x, pulse)) # 将这 8 个采样点接到信号的末尾
    plt.figure(0)
    plt.plot(x, '.-')
    plt.grid(True)
    plt.show()

.. image:: ../_images/pulse_shaping_python1.png
   :scale: 80 %
   :align: center
   :alt: 用 Python 仿真得到的时域冲激序列。

此时我们的符号仍然是 1 和 -1。不要纠结于我们使用了冲激这件事。实际上，*不要* 去可视化冲激响应，而是把它当作一个数组来理解可能会更简单：

.. code-block:: text

 比特序列     [0, 1, 1, 1, 1, 0, 0, 0, 1, 1]
 BPSK 符号    [-1, 1, 1, 1, 1, -1, -1, -1, 1, 1]
 每个符号用 8 个采样点表示时的序列
 [-1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, ...]

我们将使用 :math:`\beta` 为 0.35 的升余弦滤波器，并将其设为 101 个抽头长度，以给信号足够的时间衰减到零。虽然升余弦方程需要我们提供符号周期和时间向量 :math:`t` ，但我们可以假设 **采样** 周期为 1 秒来 "归一化" 我们的仿真。这意味着我们的符号周期 :math:`Ts` 为 8，因为我们有每个符号 8 个采样点。于是我们的时间向量将是一个整数列表。根据升余弦方程的特性，我们希望 :math:`t=0` 位于中心。我们将生成从 -50 到 +50 的长度为 101 的时间向量。

.. code-block:: python

    # 创建升余弦滤波器
    num_taps = 101
    beta = 0.35
    Ts = sps # 假设采样率为 1 Hz，那么采样周期为 1 秒，符号周期为 8 秒
    t = np.arange(num_taps) - (num_taps-1)//2
    h = np.sinc(t/Ts) * np.cos(np.pi*beta*t/Ts) / (1 - (2*beta*t/Ts)**2)
    plt.figure(1)
    plt.plot(t, h, '.')
    plt.grid(True)
    plt.show()


.. image:: ../_images/pulse_shaping_python2.png
   :scale: 80 %
   :align: center
   :alt: 滚降因子为 0.35、长度为 101 个抽头的升余弦滤波器的脉冲响应。

注意输出确实衰减到了零。我们使用每个符号 8 个采样点这一设定决定了这个滤波器看起来有多窄以及它衰减到零的速度有多快。上面的脉冲响应看起来就像一个典型的低通滤波器，我们实际上无法仅从外观上判断它是专门的脉冲整形滤波器还是其他普通的低通滤波器。

最后，我们可以用该滤波器对信号 :math:`x` 进行滤波并查看结果。不要过分关注代码中引入的 for 循环，我们会在代码块之后讨论它存在的原因。

.. code-block:: python

    # 对信号进行滤波，实现脉冲整形
    x_shaped = np.convolve(x, h)
    plt.figure(2)
    plt.plot(x_shaped, '.-')
    for i in range(num_symbols):
        plt.plot([i*sps+num_taps//2,i*sps+num_taps//2], [0, x_shaped[i*sps+num_taps//2]])
    plt.grid(True)
    plt.show()

.. image:: ../_images/pulse_shaping_python3.svg
   :align: center
   :target: ../_images/pulse_shaping_python3.svg
   :alt: 经过脉冲整形的 BPSK 信号，竖线标出了理想的采样时刻。

这个结果信号是由许多脉冲响应叠加而成的，其中大约一半的脉冲响应先乘以了 -1。虽然看起来可能很复杂，但我们会一起来分析。

首先，由于滤波器和卷积运算的特性，数据前后会存在一些瞬态采样点。这些额外的采样点会包含在我们的传输中，但它们并不包含真正的脉冲 "峰值"。

其次，竖直线是在 for 循环中创建的，用于辅助可视化。它们旨在标示 :math:`Ts` 间隔出现的位置，这些间隔代表接收机对信号进行采样的位置。观察可以发现，在每个 :math:`Ts` 间隔处，曲线的值恰好为 1.0 或 -1.0，这使得它们成为理想的采样时刻。

如果我们要将这个信号上变频并发射出去，接收机就需要确定 :math:`Ts` 的边界在哪里，例如使用符号同步算法。这样接收机才能 *精确地* 知道何时采样以获得正确的数据。如果接收机采样稍早或稍晚，由于 ISI 的存在，它会看到略有偏差的值；如果偏差太大，接收到的就会是一堆奇怪的数字。

下面是一个使用 GNU Radio 创建的示例，它展示了在正确和错误的时刻采样时 IQ 图（即星座图）的样子。原始脉冲的比特值已标注在图上。

.. image:: images/symbol_sync1_zh.svg
   :scale: 50 %
   :align: center
   :alt: 经过脉冲整形的信号和各个脉冲所对应的比特值。

下图代表理想的采样时刻以及对应的 IQ 图：

.. image:: images/symbol_sync2_zh.svg
   :scale: 40 %
   :align: center
   :alt: 在 GNU Radio 中仿真得到的理想采样时刻及对应的星座图。

与之对比，下图展示了最差的采样时刻。注意星座图中出现了三个聚类。我们恰好在每两个符号的正中间进行采样，因此采样值会有很大偏差。

.. image:: images/symbol_sync3_zh.svg
   :scale: 40 %
   :align: center
   :alt: 恰好在两个符号的正中间采样时，星座图中的点聚成了三簇。

这是另一个不良采样时刻的例子，它介于理想情况和最差情况之间。注意此时出现了四个聚类。在高 SNR 下，我们或许勉强能用这个采样时刻，但这并不可取。

.. image:: images/symbol_sync4_zh.svg
   :scale: 40 %
   :align: center
   :alt: 采样时刻稍有偏差时，星座图中的点聚成了四簇。

请记住，时域图中没有显示 Q 值，因为它们近似为零，所以 IQ 图仅在水平方向上展开。

如果你想自己动手试试，可以使用下面这个交互式的 GNU Radio 流图。它会生成一个 `经过 RRC 脉冲整形的 BPSK 信号 <https://gnuradioworld.com/examples/filter/pulse-shaping-rrc-eye/>`_ ，让它依次通过一个有噪声的信道和一个匹配滤波器，然后对它进行采样。
你可以通过滑块来调整采样时刻（以采样点为单位）。
先将滑块保持在 0，此时星座图上的点会紧紧地聚成两簇。现在让采样时刻慢慢偏离脉冲的峰值，看看这些点是如何向原点靠拢的。是不是和上面几幅图一样？
你还可以调整滚降因子，看看 β 是如何同时影响信号占用的带宽和眼图（我们下一节要讨论的内容）的。

.. raw:: html

   <!-- ════════ GNU RADIO WORLD EMBED ════════ -->
   <iframe
             src="https://gnuradioworld.com/?embed=1&zoom=60%#example=filter/pulse_shaping_rrc_eye"
             title="PySDR：RRC 脉冲整形、眼图与采样时刻"
             loading="lazy"
             allow="cross-origin-isolated; fullscreen"
             style="display:block; width:100%; aspect-ratio:21/9; min-height:345px; border:0; margin:18px auto 26px;"
           ></iframe>
   <!-- ════════ /GNU RADIO WORLD EMBED ════════ -->

**********************************
眼图
**********************************

刚才我们对信号进行了脉冲整形，并且尝试着在不同的时刻对它进行采样。那么，有没有办法一眼就看出整个信号的质量如何呢？
有一个很经典的工具叫做眼图（Eye Diagram）。
它的原理很简单。让刚才经过脉冲整形的信号通过接收端的匹配滤波器，然后每隔一个符号周期截取一小段波形（这里每段的长度为两个符号周期），再把它们都叠在一起。
由于每一段都是按符号周期对齐的，叠加后我们就会看到一个重复出现的图案。稍微发挥一下你的想象力，看看它像不像一只眼睛？

.. image:: images/eye_diagram_zh.svg
   :align: center
   :target: ../_images/eye_diagram_zh.svg
   :alt: 使用升余弦滤波器进行脉冲整形的 BPSK 信号的眼图。

你从上图中观察到了什么？
在理想的采样时刻（图中的竖直虚线，我们特意将它放在了 x = 0 处），所有的曲线都集中在 :math:`+1` 和 :math:`-1` 附近，而在相邻两个采样时刻之间，这些曲线就散开了，有些还会相互交叉。
中间空出来的部分就是我们所说的 “眼睛”。从这只眼睛睁开的大小，我们就能看出信号能容忍多大的定时误差和噪声。

眼睛张开的 *高度* 代表了我们的幅度裕量。比如，本来应该采到一个 1，叠加多大的噪声才会使采样值跑到 0 以下呢？
眼睛张开的 *宽度* 代表了我们的定时裕量。也就是说，接收机的采样时钟偏离理想采样时刻多少，符号间干扰（ISI）才会开始让这只眼睛闭上呢？
眼睛睁得越大，信号就越容易接收。如果眼睛已经闭上了，或者看起来模糊不清，就说明噪声、ISI 或者定时误差已经让我们没有多少裕量了。
其实，这和我们刚才通过星座图观察采样时刻对接收信号的影响是一回事，只不过换了一种可视化方式。

上面我们用的是实数信号（BPSK），所以只需要看 I 分量。那么对于 QPSK 或者 QAM 这样的复数信号呢？
由于 I 和 Q 分量各自携带了符号，我们需要 **分别为 I 和 Q 绘制眼图** 。通常你会看到两幅并排放在一起的眼图，要想可靠地接收信号，两只眼睛都得睁开才行。

为了更直观地理解眼图，你可以试试下面的交互式示例。它会随机生成一系列符号，使用升余弦滤波器进行脉冲整形，然后将波形叠加起来，实时绘制出眼图。
试着拖动滑块，给信号加一些噪声（降低 SNR）、引入一些定时抖动（Timing Jitter），或者改变滚降因子，看看这只眼睛是如何睁开和闭上的。
你会发现，噪声使眼睛在竖直方向上变小（幅度裕量减小），而定时抖动则让它在水平方向上变窄（定时裕量减小）。

再试试把 BPSK 换成 4-ASK（回忆一下，4-ASK 使用 4 种不同的幅度，每个符号携带 2 比特的信息）。这时一只大眼睛就变成了上下排列的三只小眼睛！
另外，注意当滚降因子减小时，信号在时域中的峰值会变大，原本只占一两个符号周期的脉冲也会延伸到好几个符号周期。
这样一来，前后多个脉冲叠加在一起时，可能的取值组合也就更多了。

.. raw:: html
   :file: includes/eye_diagram.html

*************
OQPSK 和 MSK
*************

对于普通的 QPSK 信号，I 和 Q 分量可能会同时发生变化，从而导致信号的幅度有很大的起伏。
有些功率放大器在信号包络（Envelope）变化较小时工作得最好，这时上述起伏就成了一个问题。

下面是一个使用升余弦滤波器进行脉冲整形的 QPSK 信号的例子。上半部分分别绘制了基带信号的 I 和 Q 分量随时间的变化，下半部分则绘制了这个复数信号的幅度。
请注意图中的竖直虚线，它们代表了符号的边界。在这张图中，每到一条竖直虚线处，I 和 Q 的值都恰好为 1 或 -1。
那么在两条虚线之间呢？当 I 和 Q 同时发生变化，恰好都经过 0 附近时，信号的幅度也就非常接近 0 了。这就是下半部分的曲线起伏如此之大的原因。

.. image:: images/qpsk_magnitude_zh.svg
   :align: center
   :target: ../_images/qpsk_magnitude_zh.svg
   :alt: QPSK 信号的 I 和 Q 分量同时接近 0 时，信号的幅度会有很大的起伏。

如果让 I 和 Q 错开半个符号周期再变化，会怎么样呢？
这就是 **偏移正交相移键控（Offset QPSK，OQPSK）** ，它只对普通的 QPSK 做了一点小小的改动，即将 Q 分量延迟半个符号周期。
这样 I 和 Q 就不会同时发生变化了，信号的相位每次只会跳变 90 度，也就不会出现一下子跳变 180 度的情况。
好处是信号的包络平稳了许多，频谱的形状却没有发生变化。

这次我们画出的是 OQPSK 信号。注意我们在原来的竖直虚线之间又加了一组竖直虚线，两组虚线相差半个符号周期。新加的虚线标示了 Q 分量可能发生变化的位置（即原来每个符号的正中间）。

.. image:: images/oqpsk_magnitude_zh.svg
   :align: center
   :target: ../_images/oqpsk_magnitude_zh.svg
   :alt: OQPSK 信号的 I 和 Q 分量错开了半个符号周期，因此幅度的起伏小了很多。

以下是使用 Python 生成经过升余弦脉冲整形的 OQPSK 信号的代码：

.. code-block:: python

   # 参数设置
   num_symbols = 200
   sps = 32         # 每个符号的采样点数
   beta = 0.35      # 滚降因子
   span = 6         # 滤波器在中心两侧各跨越多少个符号周期

   # 生成 QPSK 符号
   bits = np.random.randint(0, 4, num_symbols)
   symbols = np.exp(1j * (np.pi/4 + bits * np.pi/2)).astype(complex)  # 相位分别为 45°、135°、225° 和 315°

   # 升余弦滤波器
   t = np.arange(-span * sps, span * sps + 1) / sps  # 以符号周期为单位
   h = np.sinc(t) * np.cos(np.pi * beta * t) / (1 - (2 * beta * t)**2 + 1e-20)

   # 在滤波前将 Q 分量的冲激序列延迟半个符号周期，让滤波器自然地生成起始波形，避免滤波后再循环移位或补零引入失真
   half = sps // 2
   I_up = np.zeros(num_symbols * sps)
   Q_up = np.zeros(num_symbols * sps)
   I_up[::sps] = np.real(symbols)
   Q_up[half::sps] = np.imag(symbols)
   I_filt = np.convolve(I_up, h, mode='same')
   Q_filt = np.convolve(Q_up, h, mode='same')
   signal = I_filt + 1j * Q_filt

我们还可以更进一步。如果将升余弦脉冲换成半正弦（Half-Sine）脉冲，我们就可以得到一个包络完全不变的信号！
半正弦脉冲整形滤波器的定义为 :math:`h(t) = \sin\left(\frac{\pi t}{T}\right)` 。经过这个滤波器后，I 和 Q 两路的每个脉冲都具有半个正弦波的形状。这样从一个符号过渡到下一个符号时，信号的相位就会连续且线性地变化。
我们称这种调制方式为 **最小频移键控（Minimum Shift Keying，MSK）** ，它是 OQPSK 的一种特殊情况。
只需将上面代码中创建升余弦滤波器的那几行替换成下面的代码，我们就得到了 MSK：

.. code-block:: python

 # ...

 # 半正弦脉冲整形（替换掉上面创建升余弦滤波器的那几行代码）
 t = np.arange(sps)
 h = np.sin(np.pi * t / sps)

 # ...

.. image:: images/msk_magnitude_zh.svg
   :align: center
   :target: ../_images/msk_magnitude_zh.svg
   :alt: MSK 信号的幅度保持不变。

可以看到，上图中表示信号包络的曲线几乎就是一条水平直线。这正是 MSK 的一大特点。

在讨论 OQPSK 和 MSK 时，“符号周期” 和 “每个符号的采样点数” 这两个概念可能会让你有些困惑。
我们把 I 和 Q 各更新一次所需的时间算作一个符号周期，还是每当 I 或 Q 中的任意一个更新一次，就算过了一个符号周期呢？
显然，按后一种方式计算，符号周期只有前者的一半。
在上面的代码中我们采用了第一种定义，但你在其他地方看到的未必也是如此。这就是为什么有时你会在诸如半正弦脉冲的定义式中看到多出来的一个因子 2。

现在让我们到频域中看看这几种信号的功率谱密度（PSD）。
使用升余弦滤波器进行脉冲整形时，QPSK 和 OQPSK 的频谱是一样的。它们的频谱非常紧凑，而且我们可以通过滚降因子来控制频谱边缘的滚降，这也是升余弦脉冲整形如此受欢迎的原因。

.. image:: images/qpsk_psd_zh.svg
   :align: center
   :target: ../_images/qpsk_psd_zh.svg
   :alt: 使用升余弦（RC）滤波器进行脉冲整形的 QPSK 或 OQPSK 信号的功率谱密度。

而对于 MSK，半正弦的脉冲形状使得频谱的主瓣宽了很多，旁瓣也高出了不少。
不过，如果接收端的 SNR 比较低，你可能根本就看不到这些旁瓣，因为它们比主瓣的峰值低了 20 dB 以上，已经淹没在底噪里了。
我们多占用了一些频谱，换来的是一个包络完全不变的信号。

.. image:: images/msk_psd_zh.svg
   :align: center
   :target: ../_images/msk_psd_zh.svg
   :alt: 使用半正弦脉冲整形的 MSK 信号的功率谱密度。

MSK 常用于卫星通信和深空通信等场景。这是因为恒定的包络可以让功率放大器更高效地工作，而在这些场景中，尽可能提高功率效率往往比节省一些频谱更为重要。
和普通的 QPSK 相比，由于 I 和 Q 之间错开了半个符号周期，OQPSK 和 MSK 的接收机都会稍微复杂一些。

下面我们把这几种信号的频谱画在同一张图中，同时也画出了采用矩形脉冲的 QPSK 信号的频谱作为参考。
请记住，只要 OQPSK 和 QPSK 使用相同的脉冲整形滤波器（例如升余弦滤波器），它们的频谱就是一样的。

.. image:: images/msk_vs_qpsk_spectrum_zh.svg
   :align: center
   :target: ../_images/msk_vs_qpsk_spectrum_zh.svg
   :alt: MSK 与采用升余弦脉冲和矩形脉冲的 QPSK 信号的频谱对比。

有趣的是，我们还可以从一个完全不同的角度推导出 MSK。它也是 **连续相位频移键控（Continuous-Phase FSK，CPFSK）** 的一种特殊情况。
在这里，我们从两个频率中选择一个来传输每个符号。关键在于，即使切换了频率，新符号的起始相位也恰好等于上一个符号结束时的相位。
这样一来，信号的包络就能保持恒定，频谱也比较紧凑。
当 CPFSK 的调制指数 :math:`h = 0.5` 时，我们得到的就是 MSK。也就是说，两个频率之间的间隔恰好为 :math:`\Delta f = \frac{1}{2T}` Hz，其中 :math:`T` 是符号周期。
此时的基带信号可以表示为：

.. math::

  s(t) = e^{j 2\pi \frac{h}{2T} \int_{-\infty}^{t} d(\tau)\, d\tau}

其中 :math:`d(\tau) \in \{-1, +1\}` 是不归零（NRZ）数据流。
其实，上式中的积分做的事情就是累加相位。每传输一个比特，相位就会在一个符号周期内旋转 :math:`\pm \frac{\pi}{2}` 。

下面是用 CPFSK 的方式生成 MSK 信号的 Python 代码。
你可能会好奇，为什么代码中用到 :code:`sps` 的地方都要除以 2 呢？
回忆一下刚才提到的两种符号周期的定义。在 CPFSK 中，每个符号对应的是 I 或 Q 中一个分量的更新，因此这里的符号周期只有前面使用 OQPSK 生成 MSK 时的一半。

.. code-block:: python

   bits = np.random.randint(0, 2, num_symbols)
   symbols = 2 * bits - 1 # 将 {0, 1} 映射到 {-1, +1}

   # 生成瞬时频偏
   mod_index = 0.5
   t = np.arange(num_symbols * sps / 2) / (sps / 2)
   freq_dev = np.zeros(num_symbols * sps // 2)
   for k, a in enumerate(symbols):
      freq_dev[k * sps // 2 : (k + 1) * sps // 2] = a * mod_index / 2.0

   phase = 2.0 * np.pi * np.cumsum(freq_dev) / (sps / 2) # 累加相位
   signal = np.exp(1j * phase)

看到了吗？虽然我们用了一种完全不同的方法，得到的信号看起来却和刚才的 MSK 信号一模一样！

.. image:: images/cpfsk_magnitude_zh.svg
   :align: center
   :target: ../_images/cpfsk_magnitude_zh.svg
   :alt: 用 CPFSK 的方式生成的 MSK 信号与之前用 OQPSK 生成的 MSK 信号具有相同的恒定包络。

******************************************
拓展阅读与 Python 示例代码
******************************************

用来绘制本章大部分图像的 Python 代码（包括前面的 Python 练习以及 OQPSK 和 MSK 的示例）可以在 `这里 <https://raw.githubusercontent.com/777arc/PySDR/refs/heads/master/figure-generating-scripts/pulse_shaping.py>`__ 找到。
你也可以 `将这些代码作为 marimo 笔记本打开 <../../marimo/pulse_shaping.html>`_ ，直接在浏览器中运行，无需安装任何软件。
