.. _freq-domain-chapter:

#####################
频率域
#####################

在本章中，我们将学习频率域（Frequency Domain， 后文简称 **频域** ）、傅里叶级数、傅里叶变换、傅里叶性质、快速傅里叶变换（FFT）、窗函数处理（Windowing）和时频谱/瀑布图（Spectrogram/Waterfall），
同时还将学习 Python 实例分析。

学习数字信号处理（DSP）和无线通信的其中一个有趣的副产品是，能让你习惯于在频域中思考。
然而，多数人对于频域的理解程度，可能仅限于在调节汽车音响的低音、中音和高音旋钮，或者简单的观察一个音频均衡器，如下图所示：

.. image:: ../_images/audio_equalizer.webp
   :align: center
   :alt: 音频均衡器。你可以分别调整各个频段的音量。

在本章结束时，你将深刻理解频域的真正含义，掌握如何在时间域（后文简称 **时域** ）和频域之间转换以及转换过程中的现象，
并掌握一些在学习数字信号处理（DSP）和软件定义无线电（SDR）时常用的核心理论。在这本书结束时，我保证你将成为一个精通频域的大师！

首先，我们为何偏爱在频域中观察信号？这里有两个示例信号，通过在时域和频域的展示，我们可以一探究竟。

.. image:: ../_images/time_and_freq_domain_example_signals_zh.svg
   :scale: 40 %
   :align: center
   :alt: 两个信号在时域和频域中的对比。在时域中它们看起来都像是噪声，在频域中却很容易区分。

就如你所见，在时域中，它们看起来就像是噪声，但在频域中我们就能观察到它们区别于众的特性！
这就是一个事实：许多在时域中看起来相同普通的事物，其实有着不同的特征。
我们通常所说的对信号进行“采样”，都是在时域下进行的，因为我们不能够在频域中 **直接** 进行信号采样。然而，有趣的事情往往发生在频域中。

***************
傅里叶级数
***************

频域的基本理念是任何信号都可以通过一系列叠加的正弦波来表达。如果我们将一个信号解构为其组成的正弦波，我们称之为傅里叶级数。以下是一个由两个正弦波组合构成的信号的示例：

.. image:: ../_images/summing_sinusoids.svg
   :align: center
   :target: ../_images/summing_sinusoids.svg
   :alt: 两个正弦波叠加在一起，构成了我们想要的信号。

下面是另一个例子，红色曲线通过累加多达 10 个正弦波来近似模拟一个锯齿波。
我们可以看到这并不是一个完美的重建：由于锯齿波的锐利跳变，需要无限多的正弦波才能完全复原这个锯齿波：

.. image:: ../_images/fourier_series_triangle.gif
   :scale: 70 %
   :align: center
   :alt: 将越来越多的正弦波叠加起来，得到的波形就越来越接近锯齿波。

有些信号需要更多的正弦波来表达，有些甚至需要无限多，尽管它们总是可以用有限数量的正弦波来近似表示。这里是另一个信号被分解成一系列正弦波的例子：

.. image:: ../_images/fourier_series_arbitrary_function.gif
   :scale: 70 %
   :align: center
   :alt: 将一串由矩形脉冲组成的信号分解为一系列正弦波的动画。

要理解我们如何将信号分解为正弦波（sine wave, 或称为 sinusoid），我们需要先回顾正弦波的三个属性：

#. 幅度（Amplitude）
#. 频率（Frequency）
#. 相位（Phase）

**幅度** 表示波的“强度”，而 **频率** 则是指每秒钟时长内完整波形的数量。
**相位** 用于表示正弦波在时间上的移动，范围从 0 到 360 度 (或 0 到 :math:`2\pi`) ，
但它必须相对于某物才有意义，比如两个频率相同的信号可能会相差 30 度的相位。


.. image:: ../_images/amplitude_phase_period_zh.svg
   :align: center
   :target: ../_images/amplitude_phase_period_zh.svg
   :alt: 正弦波的幅度、相位和周期示意图。频率是周期的倒数。

此时，你或许已经意识到了“信号”本质上就是一个函数，通常是在“时间”这个轴（即 x 轴）上来表示的。
另外一个容易记忆的特性是 **周期** ，它是 **频率** 的倒数。正弦波的 **周期** 是波完成一个循环所需的时间，单位是秒。
因此，频率的单位是 1/秒，或者赫兹（Hz）。

当我们将信号分解为一系列的正弦波时，每一个波都会有一定的 **幅度** 、**相位** 和 **频率** 。
每个正弦波的 **幅度** 将告诉我们原始信号中该 **频率** 的强度。先不用过多担心 **相位** ，
其实你只需意识到 :math:`sin()` 和 :math:`cos()` 之间唯一的区别就是一个相位移动（时间位移）。

理解概念比解决傅里叶级数的实际方程更重要，但是对于那些对方程感兴趣的人，我推荐他们参考 Wolfram 的简洁解释：https://mathworld.wolfram.com/FourierSeries.html。

********************
时间-频率对
********************

我们已经确定信号可以表示为正弦波，它具有若干特性。现在，我们将学习如何在频域中绘制信号。
时域展示了信号随时间的变化，而频域显示了信号在哪些频率中占据了多少份额。
在频谱图中，x 轴不再是时间而是频率。我们可以 *同时* 在时域和频域中绘制一个给定的信号。
让我们从一些简单的例子开始。

下面是一个频率为 :math:`f` 的正弦波，在时域和频域中的样子：

.. image:: ../_images/sine-wave_zh.svg
   :scale: 70 %
   :align: center
   :alt: 正弦波的时域和频域图。图中正弦波的频率对应频谱中冲激所在的位置。

时域图应该看起来非常熟悉，它是一个振荡函数。
不用担心它在周期中的启动点或持续的时间长短。
关键点是信号只有一个 **单一频率** ，这也是为什么我们在频谱图中看到一个单一的尖峰。
正弦波在哪个频率上振荡，在频谱图中就会在哪个位置看到尖峰。
数学上对这样的尖峰的专业术语叫做“冲激”。

那么如果我们在时域图中有一个冲激会怎样呢？试想录音中有人拍手或者用锤子钉钉子的声音。这时，时频对应关系就不那么直观了。

.. image:: ../_images/impulse_zh.svg
   :scale: 70 %
   :align: center
   :alt: 时域中的一个冲激在频域中对应一条水平线，也就是说，它包含所有频率的分量。

如我们所见，在时域中的冲激在频域中却是扁平的，也就是说它含有几乎每一个频率。
没有理论上完美的冲激，因为这意味着它必须在时域中无限短。
就像正弦波一样，冲激在时域中发生的位置并不重要。这里只需要重点理解：时域中的快速变化意味着大量不同频率的杂糅。

接下来，让我们看一下方波在时域和频域中的图像：

.. image:: ../_images/square-wave_zh.svg
   :align: center
   :target: ../_images/square-wave_zh.svg
   :alt: 方波的时域和频域图。频谱中各个尖峰的包络呈 sinc 函数的形状。

这个的频谱图同样也不太直观。
我们可以看到频域中有一个强烈的尖峰恰好出现在方波的频率上，而随着频率的提高还会出现更多的尖峰。
这是因为像上一个例子中所说，时域中的快速变化意味着杂糅的大量不同频率。
它们以一定的间隔出现尖峰，而且强度会慢慢衰减（这个衰减过程会无限进行下去）。
时域中的方波，在频域中呈现出 :math:`sin(x)/x` 的形态（也就是所谓的 :math:`sinc` 函数）。

那么如果我们在时域有一个恒定的信号会怎样呢？答案是：恒定的信号没有“频率”，我们一起来看看：

.. image:: ../_images/dc-signal_zh.svg
   :scale: 80 %
   :align: center
   :alt: 时域中的直流信号在频域中对应一个位于 0 Hz 处的冲激。

在频域中，我们会在 0 Hz 位置看到一个峰值，这是由于即使“无”频率，频域也不会真正的“空白”。
这种情况只会在没有信号存在的情况下出现，例如在时域中所有值都为 0。
我们通常将频域中的 0 Hz 称为“直流（DC）”，这是由于它由时域中的直流信号（一个恒定且不变的信号）产生的。
值得注意的是，当我们增加时域中直流信号的幅度时，频域中在 0 Hz 处的峰值也会相应地增加。

在后续的学习过程中，我们会详细讲解频谱图中纵坐标的具体含义。但现在，你可以把它看作是某种幅度，这个幅度反映了时域信号中某频率成分的强度。

*****************
傅里叶变换
*****************

数学上，傅里叶变换（Fourier Transform）是一种时域到频域的 “变换”。其定义如下：

.. math::
   X(f) = \int x(t) e^{-j2\pi ft} dt

为信号 :math:`x(t)` 我们可以使用下面的公式得到其频域版本 :math:`X(f)` 。
我们将以 :math:`x(t)` 或 :math:`y(t)` 来表示函数的时域版本，
相应的以 :math:`X(f)` 和 :math:`Y(f)` 来表示其频域版本。
注意 :math:`t` 代表时间，而 :math:`f` 代表频率。 :math:`j` 只是虚数单位而已，
你可能在高中数学课上见过用 :math:`i` 来表示它。
在工程和计算机科学中使用” :math:`j` “，因为在这些领域中” :math:`i` “通常指电流，并且在编程中常常作为循环变量使用。

要从频域返回到时域几乎是一样的，除了一个负号：

.. math::
   x(t) = \int X(f) e^{j2\pi ft} df

请注意，许多教科书和其他资源使用 :math:`w` 代替 :math:`2\pi f`，其中 :math:`w` 是以弧度每秒为单位的角频率，
而 :math:`f` 是以 Hz 为单位。你只需要知道：

.. math::
   \omega = 2 \pi f

即使它在许多方程中增加了一个 :math:`2 \pi` 项，在实际中我们更倾向于使用频率的 Hz 单位，
因为在大多数 SDR 和射频信号处理应用中我们使用的都是 Hz 单位。

上述傅里叶变换的方程是连续形式，其实你只会在数学问题中看到它。离散形式的方程才更接近于它在代码中实现的形态：

.. math::
   X_k = \sum_{n=0}^{N-1} x_n e^{-\frac{j2\pi}{N}kn}

请注意，主要区别在于我们用求和替换了积分。指标 :math:`k` 从 0 到 N-1。

如果这些方程对你来说没有多大意义，也没关系。实际上，我们不直接使用它们也可以用 DSP 和 SDR 做一些很酷的事情！

*************************
时间-频率性质
*************************

我们之前检查了信号在时域和频率域中的表现形式的例子。现在，我们将涵盖五个重要的“傅里叶性质”。
这些性质告诉我们，如果我们对时域信号做 ____ ，那么 ____ 将发生在频域信号上。
这将给我们一些重要的深入了解，关乎实践中我们将对时域信号执行的 DSP。

1. 线性性质:

.. math::
   a x(t) + b y(t) \leftrightarrow a X(f) + b Y(f)

这个特性可能是最容易理解的。如果我们在时间上加总两个信号，那么在频域中对应的也会是两个频域信号的加和。这也告诉我们，如果我们将其中一个信号乘以一个缩放因子，频域中的表示也会相同比例地缩放。这个特性的实用性会在我们加总多个信号时变得更加明显。

2. 频移性质:

.. math::
   e^{2 \pi j f_0 t}x(t) \leftrightarrow X(f-f_0)

:math:`x(t)` 左边的项我们称之为"复数正弦波"或"复数指数"。
目前，我们所需要知道的是，它本质上就是一个频率为 :math:`f_0` 的正弦波。
这个属性告诉我们，如果我们将一个信号  :math:`x(t)` 与一个正弦波相乘，
那么在频率域我们得到的是 :math:`X(f)`，只是频率偏移了一定的 :math:`f_0`。这种频偏用可视化可能更好展现：

.. image:: ../_images/freq-shift_zh.svg
   :align: center
   :target: ../_images/freq-shift_zh.svg
   :alt: 频移前后，信号的频谱在频率轴上的位置发生了变化。

频移操作对于 DSP 应用来说是非常重要的，因为我们出于多种原因需要将信号在频率上进行上移或下移。
这个性质告诉我们如何去实现（通过乘以一个正弦波）。这里是另一种可视化这个性质的方法：

.. image:: ../_images/freq-shift-diagram_zh.svg
   :align: center
   :target: ../_images/freq-shift-diagram_zh.svg
   :alt: 在时域中将信号与一个复数正弦波相乘，就可以对它进行频移。

3. 时域缩放性质:

.. math::
   x(at) \leftrightarrow X\left(\frac{f}{a}\right)

在方程的左边，我们可以看到在时域中对我们的信号 :math:`x(t)` 进行了缩放。
这里有一个信号在时间上缩放的例子，我们看看频域上发生了什么变化：

.. image:: ../_images/time-scaling_zh.svg
   :align: center
   :target: ../_images/time-scaling_zh.svg
   :alt: 将信号在时域中压缩，它的频谱就会展宽，反之亦然。

时域上的缩放本质上是在 x 轴上缩小或扩展信号。这一属性告诉我们，在时域上的缩放会导致在频域上的逆向缩放！
例如，当我们更快地传输比特流时，结果是使用了更大的带宽。这一属性有助于解释为什么更高数据率的信号会占用更多的带宽/频谱资源。
如果时频缩放是成正比而不是成反比的，那么蜂窝运营商可以以超快速度传输数据，还不用为频谱支付数十亿美元！不幸的是，情况并非如此。

已经熟悉这个属性的人可能会注意到这里缺少一个缩放因子：为了简单起见，它被省略了，而且在实际应用中这没有区别。

4. 时域卷积性质:

.. math::
   \int x(\tau) y(t-\tau) d\tau  \leftrightarrow X(f)Y(f)

因为我们考察的是在时域中将 :math:`x(t)` 与 :math:`y(t)` 进行卷积后的性质，所以称之为卷积性质。
你可能还不知道卷积操作是什么，姑且将它想象成一种互相关运算吧，我们将在 :ref:`这一章 <convolution-section>`  更深入地探讨卷积。
当我们在时域对信号进行卷积时，其等效于在频率域将那两个信号相乘。
这与将两个信号相加非常不同。当你将两个信号相加时，如我们所见，实质上没有什么变化，你只是简单地将它们的频率域版本相加在一起。
但是当你将两个信号卷积时，就好像从它们创建了一个新的第三个信号。卷积是数字信号处理（DSP）中最重要的技术，尽管我们必须先理解滤波器的工作原理才能完全掌握它。

在我们继续前进之前，先简要解释一下这个性质为什么这么重要。请考虑这样一种情况：你有一个想要接收的信号，而旁边就有一个干扰信号。

.. image:: ../_images/two-signals_zh.svg
   :align: center
   :target: ../_images/two-signals_zh.svg
   :alt: 在频谱图上，我们想要接收的信号旁边还有一个干扰信号。

掩码（masking）在编程中的应用非常广泛，我们在这里就利用一下这个概念。如果我们能创建下面的掩码，并将其与上方的信号相乘，以便屏蔽我们不想要的信号，那会怎样？

.. image:: ../_images/masking_zh.svg
   :align: center
   :target: ../_images/masking_zh.svg
   :alt: 将信号的频谱与掩码相乘，滤除干扰信号，只留下我们想要的信号。

我们通常在时域进行 DSP 操作，那么我们利用时域卷积性质来看看如何在频域进行这种掩码。假设 :math:`x(t)` 是我们接收到的信号。
:math:`Y(f)` 是我们想要在频域应用的掩码，:math:`y(t)` 是这个掩码的时域表示，
如果我们将它与 :math:`x(t)` 进行卷积，我们就可以“过滤掉”我们不想要的信号。

.. math::
   \int \overbrace{x(\tau)}^{\text{接收信号}}\,\underbrace{y(t-\tau)}_{\text{掩码}}\,d\tau
   \quad \leftrightarrow \quad
   \overbrace{X(f)}^{\text{接收信号}}\,\underbrace{Y(f)}_{\text{掩码}}

当我们讨论过滤需求时，这个时域卷积性质就很有用了。

5. 频域卷积性质:

最后，我想指出卷积特性反过来也是成立的，尽管我们不会像使用时域卷积那样频繁地使用它：

.. math::
   x(t)y(t)  \leftrightarrow  \int X(g) Y(f-g) dg

其实还有很多其他性质，但在我看来上述五个是最关键的。
我们没有逐一推敲每个性质的推导证明，但是，关键点在于我们使用这些数学性质来进行信号分析处理时，
真实信号会发生什么改变。不用纠结于数学公式，确保自己理解了每个性质到底意味着什么就足够了。

******************************
快速傅里叶变换（FFT）
******************************

现在回到傅里叶变换（Fourier Transform）。
我已经给你展示过了离散傅里叶变换的公式，但其实在 99.9% 的编码场景下用的都是 FFT 函数，即 :code:`fft()`。
快速傅里叶变换是离散傅里叶变换的一种实现算法，自几十年前发展起来后，即便离散傅里叶变换有许多不同的实现方式，FFT 仍是首选。
事实上，从其以“ F ”（Fast，快速）作为首字母的命名就可以看出其效率之高！

FFT 是一个单输入单输出的函数。它负责将信号从时域转换到频域。

.. image:: ../_images/fft-block-diagram_zh.svg
   :align: center
   :target: ../_images/fft-block-diagram_zh.svg
   :alt: FFT 函数有一个输入和一个输出，输入的是时域信号，输出的是频域信号。

在这本书中，我们将仅关注一维的 FFT（二维 FFT 用于图像处理及其他应用中）。
在本书的例子中，FFT 的输入是由一系列时域采样点组成的向量，输出则是这个向量在频域中的表示。
输出向量和输入向量的长度总是相同的。例如，如果我们给 FFT 输入 1024 个采样点，就会得到 1024 个频点。
刚接触 FFT 时，你可能会觉得有点奇怪。我们把 FFT 的输出画出来，为什么输入的时域采样点数变了，x 轴所表示的频率范围却没有变呢？
我们可以通过观察输入和输出数组及其索引来可视化说明这一点：


.. image:: ../_images/fft-io_zh.svg
   :align: center
   :target: ../_images/fft-io_zh.svg
   :alt: FFT 的输入和输出示意图。输入中相邻两个采样点的时间间隔为 Δt，输出中相邻两个频点的频率间隔为 Δf。

由于输出是在频域中，所以 x 轴的范围只取决于采样率，我们将在下一章节中详细介绍这一点。
当输入向量中包含更多的采样点时，我们就能获得更高的频率分辨率（当然，要处理的采样点也就更多了）。
通过增加输入的大小，我们实际上并不能“看到”更多的频率。唯一能“看到”更多频率的方法是提高采样率（即减小采样周期 :math:`\Delta t`）。

如何可视化 FFT 的输出呢？我们举个例子来说明。
假设我们的采样率是每秒一百万个采样点（1 MHz），那么在 FFT 输出中我们只能看到最高 0.5 MHz 的信号（我们将在下一章学到原因），
无论我们给 FFT 输入多少个采样点，都不会改变这一点。我们可以用下图来表示 FFT 输出的这一特性。

.. image:: ../_images/negative-frequencies_zh.svg
   :align: center
   :target: ../_images/negative-frequencies_zh.svg
   :alt: FFT 输出的频率范围包括负频率和正频率两部分。

其输出显示的频率范围总是从 :math:`\text{-} f_s/2` 到 :math:`f_s/2`，其中 :math:`f_s` 代表采样率。
即，输出总会有负频率部分和正频率部分。如果输入是复信号，负频率部分和正频率部分会不同；如果输入是实信号，这两部分则会相同。

至于上图横轴的单位长，即每个频率间隔（frequency bin） 对应的是 :math:`f_s/N` 赫兹。
也就是说，每次做 FFT 时，输入的采样点越多，频率分辨率就越高。如果你刚开始接触这个领域，可以先忽略这个细节。
数学上，最后一个索引并不 *完全* 对应 :math:`f_s/2`，而是 :math:`f_s/2 - f_s/N` 。
对于很大的 :math:`N` 而言，可以视其近似为 :math:`f_s/2` 。

********************
负频率
********************

那么负频率又是什么呢？目前，你只需要记住它们与使用复数（虚数）有关：在传输/接收射频（RF）信号时，实际上并不存在物理意义上的“负频率”，这只是我们创造的一种表示方法。
为了让你能直观理解它的意义：假设我们将SDR接收设备的中心频率调到 100 MHz（常见的 FM 广播频段）并以 10 MHz 的速率采样，
我们将可以观察到 95 MHz 至 105 MHz 的频谱，假设现在频谱上有三个信号存在：

.. image:: ../_images/negative-frequencies2_zh.svg
   :align: center
   :target: ../_images/negative-frequencies2_zh.svg
   :alt: 将 SDR 的中心频率设置为 100 MHz，在 95 MHz 到 105 MHz 之间可以看到三个信号。

那么，把 SDR 给我们的 IQ 采样点变换到频域后，看到的频谱是什么样的呢？

.. image:: ../_images/negative-frequencies3_zh.svg
   :align: center
   :target: ../_images/negative-frequencies3_zh.svg
   :alt: 在这个例子中，低于 SDR 调谐频率的信号在基带处就对应负频率。

虽然接收信号的中心频率被调到了 100MHz，但是在接受结果中，97.5 MHz 的信号实际会显示为 -2.5 MHz，负频率出现了！
但是实际上，仅仅是因为它低于中心频率而已。当我们学习更多关于采样的知识并且积累了 SDR 设备的使用经验后，你将彻底明白为什么会发生这个转换。

从数学角度来看，通过观察复指数函数 :math:`e^{2j \pi f t}` 可以理解负频率。如果我们代入一个负频率，可以看到它是一个沿相反方向旋转的复正弦波。

.. math::
   e^{2j \pi f t} = \cos(2 \pi f t) + j \sin(2 \pi f t) \quad \textcolor{blue}{\text{蓝色}}

.. math::
   e^{2j \pi (-f) t} = \cos(2 \pi f t) - j \sin(2 \pi f t) \quad \textcolor{red}{\text{红色}}

.. image:: ../_images/negative_freq_animation_zh.gif
   :align: center
   :scale: 75 %
   :target: ../_images/negative_freq_animation_zh.gif
   :alt: 正频率和负频率的两个复数正弦波在复平面上沿相反的方向旋转。

之所以用复指数来解释，是因为单独的 :math:`cos()` 或 :math:`sin()` 其实同时包含正频率和负频率成分，这可以从欧拉公式应用于频率为 :math:`f` 的正弦波看出来：

.. math::
   \cos(2 \pi f t) = \underbrace{\frac{1}{2} e^{2j \pi f t}}_{\text{正频率}} + \underbrace{\frac{1}{2} e^{-2j \pi f t}}_{\text{负频率}}

.. math::
   \sin(2 \pi f t) = \underbrace{\frac{1}{2j} e^{2j \pi f t}}_{\text{正频率}} - \underbrace{\frac{1}{2j} e^{-2j \pi f t}}_{\text{负频率}}

因此，在射频信号处理中，我们通常使用复指数而不是余弦和正弦函数。

****************************
时域中的顺序并不重要
****************************

在我们开始深入探讨 FFT 之前，还有最后一个性质需要了解。
FFT 函数的行为有点像将输入从时域上压扁然后吐出一个频域上的结论，同时这个频域的结果会具备不同的分量和尺度。
也就是说，FFT的输出已经“跳出”了时间维度！
有一个很好的角度可以帮你深刻理解这一点：在时域中改变事件发生的顺序并不会改变信号中的频率成分。
也就是说，下面两个信号的 FFT 输出将都有相同的两个峰值，因为信号只是不同频率的两个正弦波。
改变正弦波发生的顺序并不改变它们是不同频率的两个正弦波这一频域上的事实。

.. image:: ../_images/fft_signal_order_zh.svg
   :scale: 50 %
   :align: center
   :alt: 调换两个正弦波出现的先后顺序，FFT 输出中的两个峰值仍然出现在相同的频率上。

理论上而言，由于时域上正弦波的相位也能不同，FFT 输出的相位也会跟着发生变化。然而，在本书的前几个章节中，我们暂且仅关注 FFT 输出的幅度。

*********************
在 Python 中使用 FFT
*********************

在了解了 FFT 的理论和性质后，现在让我们来看一些 Python 代码并实操 NumPy 的 FFT 函数：:code:`np.fft.fft()` 。
建议你在自己的电脑上使用 Python 控制台或者 IDE 软件跟随操作，但如果实在不方便，你也可以暂时使用导航栏左侧底部链接的在线 Python 控制台。

首先我们需要在时域创建一个信号。
你可以在你的 Python 控制台中跟着做。
为了简化问题，我们将制造一个 0.15 Hz 的简单正弦波。我们还将使用 1 Hz 的采样率，也就是说我们在 0 秒、1 秒、2 秒、3 秒等时间点进行采样。

.. code-block:: python

 import numpy as np
 t = np.arange(100)
 s = np.sin(0.15*2*np.pi*t)

如果我们绘制 :code:`s` ，它将看起来像这样：

.. image:: ../_images/fft-python1_zh.svg
   :target: ../_images/fft-python1_zh.svg
   :align: center
   :alt: 用 NumPy 生成的频率为 0.15 Hz 的正弦波，共有 100 个采样点。

接下来，让我们使用 NumPy 中的 FFT 函数：

.. code-block:: python

 S = np.fft.fft(s)

如果我们打印 :code:`S` ，将会看到它是一个复数数组：

.. code-block:: python

    S =  array([-0.01865008 +0.00000000e+00j, -0.01171553 -2.79073782e-01j,0.02526446 -8.82681208e-01j,  3.50536075 -4.71354150e+01j, -0.15045671 +1.31884375e+00j, -0.10769903 +7.10452463e-01j, -0.09435855 +5.01303240e-01j, -0.08808671 +3.92187956e-01j, -0.08454414 +3.23828386e-01j, -0.08231753 +2.76337148e-01j, -0.08081535 +2.41078885e-01j, -0.07974909 +2.13663710e-01j,...

一个提示：无论你在何时何地遇到了复数，请尝试计算其幅度和相位看看能否得到一些有意义的信息。
在大多数编程语言中，:code:`abs()` 是用来计算复数幅度的函数，而计算相位的函数可能各不相同，
在 Python 中，Numpy 提供的 :code:`np.angle()` 将返回以弧度为单位的相位。

.. code-block:: python

 import matplotlib.pyplot as plt
 S_mag = np.abs(S)
 S_phase = np.angle(S)
 plt.plot(t,S_mag,'.-')
 plt.plot(t,S_phase,'.-')

.. image:: ../_images/fft-python2_zh.svg
   :target: ../_images/fft-python2_zh.svg
   :align: center
   :alt: FFT 输出的幅度和相位，横轴为数组的索引。

目前我们没有为这个图提供任何 x 轴信息，它仅仅是数组的索引（从 0 开始计数）。
基于数学原因，FFT 的输出具有以下格式：

.. image:: ../_images/fft-python3_zh.svg
   :align: center
   :target: ../_images/fft-python3_zh.svg
   :alt: 进行 FFT 移位之前，直流、正频率和负频率在 FFT 输出数组中的排列顺序。

但我们想要将 0 Hz（直流）放在中心，负频率放在左边（这是这个领域中大家喜欢的可视化习惯）。
因此，任何时候算完 FFT 都会跟着进行一次“FFT 移位（FFT shift）”，实际上就是一个简单的数组重新排列操作，有点像循环移位，
说白了就是“把这个摆在这里，那个挪过去”。下面的图示完整地定义了 FFT 移位操作做了什么：

.. image:: ../_images/fft-python4_zh.svg
   :align: center
   :target: ../_images/fft-python4_zh.svg
   :alt: 经过 FFT 移位后，直流位于中间，负频率在左侧，正频率在右侧。

好消息是，NumPy 内置了 FFT 移位函数：:code:`np.fft.fftshift()`。
我们只需要将 :code:`np.fft.fft()` 这行替换为：

.. code-block:: python

 S = np.fft.fftshift(np.fft.fft(s))

我们还需要确定 x 轴的数值/标签。
回想一下，之前为了简化问题，我们使用了 1 Hz 的采样率。这意味着频率域图的左边缘是 -0.5 Hz，右边缘是 0.5 Hz
（如果你暂时不知道为何也没关系，当你看完关于采样的章节 :ref:`sampling-chapter` 之后就会明白了）。
我们先记住采样率为 1 Hz 的假定，并且用正确的 x 轴标签来绘制FFT输出的幅度和相位图。下面是这个 Python 示例的最终版本以及输出结果：

.. code-block:: python

 import numpy as np
 import matplotlib.pyplot as plt

 Fs = 1 # Hz
 N = 100 # 要处理的采样点数，也就是 FFT 窗口的大小

 t = np.arange(N) # 因为采样率是 1 Hz
 s = np.sin(0.15*2*np.pi*t)
 S = np.fft.fftshift(np.fft.fft(s))
 S_mag = np.abs(S)
 S_phase = np.angle(S)
 f = np.arange(Fs/-2, Fs/2, Fs/N)
 plt.figure(0)
 plt.plot(f, S_mag,'.-')
 plt.figure(1)
 plt.plot(f, S_phase,'.-')
 plt.show()

.. image:: ../_images/fft-python5_zh.svg
   :target: ../_images/fft-python5_zh.svg
   :align: center
   :alt: 进行 FFT 移位之后的幅度图和相位图。幅度图在 0.15 Hz 和 -0.15 Hz 处各有一个峰值。

请注意，我们在 0.15 Hz 处看到了峰值，这正是我们在创建正弦波时使用的频率，这意味着我们的 FFT 算法有效！
即使我们不知道这个正弦波是怎么生成的，手上只有一串采样点，也可以用 FFT 算出它的频率。
我们在 -0.15 Hz 处也看到一个峰值的原因是它是一个实信号而不是复信号，我们稍后会更深入地讨论这个问题。

******************************
窗函数处理
******************************

当我们使用 FFT 来测量我们信号的频率分量时，背后的数学前提是这个信号是 *周期性* 信号的一部分。
你可以想象一下，把我们提供的这段信号首尾相接，无限重复下去，最后一个采样点后面紧跟着的就是第一个采样点。
因此，我们希望这段信号首尾的采样值尽可能接近。
否则，两段信号相接的地方就可能出现突变，在频域中产生许多原来并不存在的峰值。
简单来说，如果我们要用 :code:`np.fft.fft(x)` 对 100 个采样点进行 FFT，
就希望 :code:`x[0]` 和 :code:`x[99]` 的值相等或接近。

我们通过“窗函数处理（Windowing）”来支持这种循环特性。
在进行 FFT 之前，我们会将信号片段与窗函数（Window Function）相乘，窗函数是任何在两端衰减至零的函数。
这确保了信号片段在相乘后将从零开始并在零结束，从而能够相互连接。
常见的窗函数包括汉明（Hamming）窗、汉宁（Hanning）窗、布莱克曼（Blackman）窗和凯撒（Kaiser）窗。
当你不应用任何窗函数时，这称为使用了“矩形”窗，因为它就像乘以一系列的 1。这里展示了几种窗函数的样子：

.. image:: ../_images/windows_zh.svg
   :align: center
   :target: ../_images/windows_zh.svg
   :alt: 矩形窗、汉明窗、汉宁窗、巴特利特窗、布莱克曼窗和凯撒窗在时域和频域中的样子。

对于初学者来说，可以直接选择 Hamming 窗。
在 Python 中可以通过 :code:`np.hamming(N)` 来创建，其中 N 是数组中的元素数量，也就是代码中的 FFT 窗口大小（size）。
为了在 FFT 之前应用窗函数处理，仅需在上文第二行代码之后插入：

.. code-block:: python

 s = s * np.hamming(100)

如果你担心选择错误的窗函数，请不用担心。
Hamming 窗、Hanning 窗、Blackman 窗和 Kaiser 窗之间的区别与完全不使用窗函数的代价相比是非常小的，
因为它们都在两侧逐渐趋于零，都解决了最主要的问题。

如果你想亲眼看看什么是频谱泄漏（Spectral Leakage），可以试试下面这个 GNU Radio 流图。有了 `GNU Radio World <https://gnuradioworld.com/examples/analog/frequency-domain-windowing/>`_ ，我们就可以直接在浏览器中运行它了。
它会生成两个频率非常接近的正弦波，其中一个比另一个弱了大约 50 dB，然后将它们的频谱画出来。

点击运行，你能找到那个较弱的信号吗？怎么只有一个峰值呢？
回忆一下，我们现在还没有加窗（也就相当于使用了矩形窗），较强的信号发生了频谱泄漏，把旁边那个较弱的信号给淹没了。
在流图运行的过程中，用鼠标中键点击频谱图，将 “FFT Window” 设置为 Blackman，看看那个较弱的信号是不是一下子就冒出来了？
你还可以试试其他的窗函数，或者改变 FFT 窗口的大小，看看会发生什么。

.. raw:: html

   <!-- ════════ GNU RADIO WORLD EMBED ════════ -->
   <iframe
             src="https://gnuradioworld.com/?embed=1&zoom=60%#example=analog/frequency_domain_windowing"
             title="PySDR：窗函数、FFT 窗口大小和瀑布图"
             loading="lazy"
             allow="cross-origin-isolated; fullscreen"
             style="display:block; width:100%; aspect-ratio:21/9; min-height:345px; border:0; margin:18px auto 26px;"
           ></iframe>
   <!-- ════════ /GNU RADIO WORLD EMBED ════════ -->

*********************************
FFT 窗口大小设置
*********************************

需要注意的最后一点是 FFT 的窗口大小设置。
最佳的 FFT 窗口大小（FFT size）总是2的幂次方，这根植于 FFT 背后的实现方式。
你也可以使用不是2的幂次方的窗口大小，但这样会慢一些。常见的窗口大小在 128 到 4,096 之间，当然你也可以选择更大的尺寸。
实际操作中，我们可能需要处理包含数百万甚至数十亿个采样点的信号，所以我们需要将信号分段，分别做 FFT。
这意味着我们将获得很多输出。我们可以选择对它们求平均或者随时间变化绘制它们的图像（特别是当信号随时间变化时）。
其实，我们不必把信号的 *每一个* 采样点都用上，也能很好地描述信号的频谱。
例如，即使你只从每 100k 个采样点中选取 1,024 个采样点进行 FFT，只要目标信号是连续的，得到的结果通常也是可以接受的。


.. _spectrogram-section:

******************************************
时频谱/瀑布图
******************************************

时频谱（Spectrogram）是显示一段时间跨度内的频率变化的图形。这实际上就是将一堆 FFT 输出垂直堆叠起来（如果你想要频率显示在水平轴上的话）。
我们也可以实时显示它，后者通常被称为瀑布图（Waterfall）。
频谱分析仪（spectrum analyzer）是用来显示这种瀑布图的设备。下图展示了如何将一串 IQ 采样点分段，绘制出时频谱。

.. image:: ../_images/spectrogram_diagram_zh.svg
   :align: center
   :target: ../_images/spectrogram_diagram_zh.svg
   :alt: 将一串 IQ 采样点分成若干段，分别进行 FFT，再把结果按时间顺序叠放起来，就得到了时频谱（瀑布图）。

由于时频谱是由一堆二维数据（FFT 输出）拼接而成的，所以它实际上是一个三维图，
因此我们必须使用颜色映射来表示 FFT 的强度（即使用不同的颜色来展示第三个维度），这些强度是我们想要绘制的“数值”。
这里是一个时频谱的示例，频率在水平方向（x 轴）上，时间在垂直方向（y 轴）上。
蓝色代表最低能量，而红色是最高能量。我们可以看到，在中心处 DC（0 Hz）有一个强烈的尖峰，周围有一个变化的信号。蓝色代表背景底噪。

.. image:: ../_images/waterfall.png
   :scale: 120 %
   :align: center
   :alt: 瀑布图的横轴代表频率，纵轴代表时间。图中蓝色的部分是底噪，正中间是直流峰值。

请记住，这只是一系列 FFT 输出的叠加，每行都是一次 FFT（严格来说，是一次 FFT 输出的幅度值）。
我们要按照 FFT 窗口的大小将输入信号分段。例如，如果每段包含 1024 个采样点，那么时频谱中的每一行就对应 1024 个采样周期。

在我们开始编写产生时频谱代码之前，这里有一个示例信号供我们使用，这是一个嵌入在白噪声中的单一频率的音调：

.. code-block:: python

 import numpy as np
 import matplotlib.pyplot as plt

 sample_rate = 1e6

 # 生成目标信号并叠加白噪声
 t = np.arange(1024*1000)/sample_rate # 时间轴
 f = 50e3 # 示例信号的频率
 x = np.sin(2*np.pi*f*t) + 0.2*np.random.randn(len(t))

这是它在时域中的样子（前 200 个采样点）：

.. image:: ../_images/spectrogram_time_zh.svg
   :align: center
   :target: ../_images/spectrogram_time_zh.svg
   :alt: 叠加了白噪声的 50 kHz 正弦波，图中只画出了前 200 个采样点。

在 Python 中，我们可以这样生成时频谱：

.. code-block:: python

 # 模拟上文生成的信号，或者你自己生成的信号

 fft_size = 1024
 num_rows = len(x) // fft_size # // 是带取整的除法算子
 spectrogram = np.zeros((num_rows, fft_size))
 for i in range(num_rows):
     spectrogram[i,:] = 10*np.log10(np.abs(np.fft.fftshift(np.fft.fft(x[i*fft_size:(i+1)*fft_size])))**2)

 # 时间从顶部开始向下递增，例如 x[0] 会作为显示的第一行（最顶行）的一部分
 plt.imshow(spectrogram, aspect='auto', extent = [sample_rate/-2/1e6, sample_rate/2/1e6, len(x)/sample_rate, 0])
 plt.xlabel("频率 [MHz]")
 plt.ylabel("时间 [s]")
 plt.show()

该操作应会生成以下结果，这算不上一个很有趣的时频谱，因为没有频率时变行为。
为什么我们只生成了一个音调，图中却有两条竖线呢？回忆一下，我们模拟的是一个实信号，它在负频率一侧的功率谱密度（PSD）与正频率一侧是对称的。
请注意，在这种实现方式中，最顶行对应的是信号的起始部分。
想看更多有趣的时频谱示例，请访问 https://www.IQEngine.org ！

.. image:: ../_images/spectrogram_zh.svg
   :align: center
   :target: ../_images/spectrogram_zh.svg
   :alt: 正弦波的时频谱。在 50 kHz 和 -50 kHz 处各有一条竖线，说明信号的频率没有随时间变化。

*********************
FFT 的代码实现
*********************

即使 NumPy 已经为我们内置了 FFT 函数，但了解一下其内部工作原理还是很有益的。
最流行的 FFT 算法是 Cooley-Tukey FFT 算法，它最初由 Carl Friedrich Gauss 于大约 1805 年发明，
然后在 1965 年被 James Cooley 和 John Tukey 重新发明并普及。

这个算法的基本版本适用于二的幂次方窗口大小的 FFT，旨在处理复数输入，但也可以处理实数输入。
这个算法的构建模块被称为蝶形运算（Butterfly），本质上是一个 N = 2 窗口大小的 FFT，包括两次乘法运算和两次求和运算：


.. image:: ../_images/butterfly.svg
   :align: center
   :target: ../_images/butterfly.svg
   :alt: Cooley-Tukey FFT 算法中的基 2 蝶形运算。

即

.. math::
   y_0 = x_0 + x_1 w^k_N

   y_1 = x_0 - x_1 w^k_N

其中 :math:`w^k_N = e^{j2\pi k/N}` 被称为旋转因子
（ :math:`N` 是 FFT 窗口大小，:math:`k` 是索引）。
注意输入和输出都是复数，例如，:math:`x_0` 可能是 0.6123 - 0.5213j，加法与乘法操作都是复数运算。

该算法是二分递归的，直到最后只剩下一系列的蝶形运算，下面用一个窗口大小为 8 的 FFT 来描述这个过程：

.. image:: ../_images/butterfly2.svg
   :align: center
   :target: ../_images/butterfly2.svg
   :alt: 使用 Cooley-Tukey 算法进行 8 点 FFT 的过程。

此模式中的每列都是一组可以并行执行的操作，总共执行了 :math:`log_2(N)` 步，
这就是为什么 FFT 计算复杂度是 :math:`O(N\log N)` ，而 DFT 是 :math:`O(N^2)` 。

对于那些喜欢用代码而不是方程来思考的人来说，
下面为你展示了一个简单的 FFT 的 Python 实现，以及一个由音调加噪声组成的示例信号，你可以用它来尝试运行 FFT。。

.. code-block:: python

 import numpy as np
 import matplotlib.pyplot as plt

 def fft(x):
     N = len(x)
     if N == 1:
         return x
     twiddle_factors = np.exp(-2j * np.pi * np.arange(N//2) / N)
     x_even = fft(x[::2]) # 递归是一种神奇的编程技巧quq
     x_odd = fft(x[1::2])
     return np.concatenate([x_even + twiddle_factors * x_odd,
                            x_even - twiddle_factors * x_odd])

 # 模拟音调加噪声
 sample_rate = 1e6
 f_offset = 0.2e6 # 与载波相偏 200 kHz
 N = 1024
 t = np.arange(N)/sample_rate
 s = np.exp(2j*np.pi*f_offset*t)
 n = (np.random.randn(N) + 1j*np.random.randn(N))/np.sqrt(2) # 单位复数噪声
 r = s + n # 信噪比为 0 dB

 # 执行 fft, fftshift, 转换为 dB 表示
 X = fft(r)
 X_shifted = np.roll(X, N//2) # 等价于 np.fft.fftshift
 X_mag = 10*np.log10(np.abs(X_shifted)**2)

 # 绘图
 f = np.linspace(sample_rate/-2, sample_rate/2, N)/1e6 # 以 MHz 为单位
 plt.plot(f, X_mag)
 plt.plot(f[np.argmax(X_mag)], np.max(X_mag), 'rx') # 展示最大值
 plt.grid()
 plt.xlabel('频率 [MHz]')
 plt.ylabel('幅度 [dB]')
 plt.show()


.. image:: ../_images/fft_in_python_zh.svg
   :align: center
   :target: ../_images/fft_in_python_zh.svg
   :alt: 用 Python 实现 FFT 的示例。图中的红叉标出了频谱的峰值。

对于那些对 JavaScript 和/或 WebAssembly 的实现感兴趣的人来说，可以查看 `WebFFT <https://github.com/IQEngine/WebFFT>`_ 库，
它用于在 Web 或 NodeJS 应用程序中执行 FFT。
该库内部包含了多种实现，并且有一个 `基准测试工具 <https://webfft.com>`_ 用来比较每种实现的性能。
