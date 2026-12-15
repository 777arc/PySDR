.. _rds-chapter:

###########################
RDS 端到端实例
###########################

.. raw:: html
   :file: includes/navigation.html

在本章中，我们将通过一个完整的例子，把前面学到的许多知识串起来，看看如何接收并解码一个真实的数字信号。
我们要研究的是广播数据系统（Radio Data System，RDS），它是一种在调频（FM）广播中嵌入少量信息（比如电台名称、歌名等）的通信协议。
在这个例子中，我们需要进行 FM 解调、频移、滤波、抽取、重采样、同步、解码，最后还要解析得到的字节。
如果你手边没有 SDR 也没关系，本章还提供了一个录制好的 IQ 文件供你测试。

********************************
FM 广播与 RDS 简介
********************************

为了理解 RDS，我们需要先来回顾一下 FM 广播，看看它的信号是如何构成的。
对于 FM 信号中的音频部分，你应该已经很熟悉了。简单来说，我们把音频信号进行频率调制，然后以电台名称中所标明的频率为中心频率发射出去。
比如 “WPGC 95.5 FM” 这个电台的中心频率就恰好是 95.5 MHz。
其实，每个 FM 电台还会将一些其他信号和音频信号放在一起进行频率调制。
先别急着去 Google 搜索 FM 信号的结构，让我们找一个实际的 FM 信号，看看对它进行 FM 解调 *之后* 的功率谱密度（PSD）。
虽然输入的是复数信号，但 FM 解调的输出是实数信号，因此我们只看正频率部分（稍后你就能看到实现这一解调过程的代码）。

.. image:: images/fm_psd_zh.svg
   :align: center
   :target: ../_images/fm_psd_zh.svg
   :alt: FM 广播信号经 FM 解调后的功率谱密度（PSD），图中可以看到 RDS 信号。

在频域中，我们可以观察到以下几个信号：

#. 0 到 17 kHz 之间有一个功率很大的信号
#. 19 kHz 处有一个单音信号
#. 以 38 kHz 为中心、带宽约为 30 kHz 的地方，有一个看起来很有意思的对称信号
#. 以 57 kHz 为中心有一个双瓣状的信号
#. 以 67 kHz 为中心有一个单瓣状的信号

仅仅通过观察 PSD，我们能得到的信息基本上就这么多了。
别忘了，这还是 FM 解调 *之后* 的 PSD。解调之前的 PSD 看起来是下面这个样子的，实在看不出什么名堂：

.. image:: images/fm_before_demod_zh.svg
   :align: center
   :target: ../_images/fm_before_demod_zh.svg
   :alt: 未经解调的 FM 广播信号的功率谱密度（PSD）。

不过有一点需要注意，在对信号进行调频时，待调制信号中所包含的最高频率越高，调频后的信号所占用的带宽也就越宽。
回过头看看第一幅 PSD 图，由于有了以 67 kHz 为中心的那个信号，最高频率分量达到了 75 kHz 左右，因此实际发射出去的 FM 信号也就占用了更宽的频谱。
将 `卡森带宽法则（Carson's Bandwidth Rule） <https://en.wikipedia.org/wiki/Carson_bandwidth_rule>`_ 应用于 FM，我们可以估算出一个 FM 电台大约占用 250 kHz 的频谱。
这也是为什么我们通常以 250 kHz 的采样率进行采样（回忆一下，使用正交采样，也就是 IQ 采样时，你能接收到的带宽等于采样率）。

顺便提一下，如果你曾经用 SDR 或频谱分析仪观察过 FM 广播频段，那么你可能见过下面这样的时频谱。
你是不是也以为紧挨着某些 FM 电台的那一块块方方正正的信号就是 RDS？

.. image:: ../_images/fm_band_psd.png
   :scale: 80 %
   :align: center
   :alt: FM 广播频段的时频谱。

其实这些方块状的信号是 HD Radio，也就是同一个 FM 电台的数字广播（播放的音频内容是一样的）。
那么为什么数字广播在接收端能得到音质更好的音频呢？因为 FM 是一种模拟调制方式，解调后总会带有一些噪声。
而对于数字信号，只要没有发生比特错误，解调、解码得到的音频中就不会带有传输过程中引入的噪声。

回到刚才我们在 PSD 中发现的那五个信号。下图标出了每个信号的用途：

.. image:: images/fm_psd_labeled_zh.svg
   :align: center
   :target: ../_images/fm_psd_labeled_zh.svg
   :alt: FM 广播信号中的各个组成部分，包括单声道与立体声音频、RDS 和 DirectBand 信号。

让我们分别来看看这几个信号（顺序不分先后）。

单声道（Mono）和立体声（Stereo）这两部分当然携带的是音频信息。它们的巧妙之处在于，将两者相加和相减就可以分别得到左、右声道的音频。

19 kHz 处的导频信号（Pilot Tone）用来解调立体声音频。
由于立体声信号的中心频率是 38 kHz，我们只需要将这个导频的频率翻倍，就可以用它作为频率和相位的参考。
将导频信号的采样点求平方，就可以得到一个频率为原来两倍的分量（回忆一下我们在 :ref:`freq-domain-chapter` 章节中学到的傅里叶变换的频移性质）。

DirectBand 曾是微软在北美运营的一个无线数据广播网络，面向消费者时也叫做 “MSN Direct”。
它可以将信息发送到便携式 GPS 接收机、手表、家用气象站等设备上，甚至还可以让用户接收到来自 Windows Live Messenger 的短消息。
DirectBand 最成功的应用之一就是在 Garmin 的 GPS 接收机上显示当地的实时路况。在智能手机普及之前，曾有数百万人使用这些 GPS 接收机。
有意思的是，DirectBand 早在 2012 年 1 月就停止服务了。那为什么在我们 2012 年之后录制的 FM 信号里还能看到它呢？
我能想到的唯一解释是，大多数 FM 发射机早在 2012 年之前就已经设计、制造好了，哪怕现在已经没有 DirectBand 的数据送进来，它们仍然在发射一些东西，也许是一些导频符号。

最后，终于轮到本章接下来要重点讨论的 RDS 了。
从第一幅 PSD 图中可以看到，RDS 信号位于立体声信号和 DirectBand 信号之间，在进行 FM 调制之前，它的带宽大约为 4 kHz。
RDS 是一种低数据率的数字通信协议，它让 FM 电台在播放音频的同时，还能够发送电台标识、节目信息、时间以及其他一些信息。
RDS 标准以 IEC 62106 的形式发布，你可以在 `这里 <http://www.interactive-radio-system.com/docs/EN50067_RDS_Standard.pdf>`_ 找到相关资料。

********************************
RDS 信号
********************************

在本章中，我们将使用 Python 来接收 RDS 信号。不过，要想搞明白该如何接收它，我们最好先了解一下这个信号是如何产生并发射出去的。

发射端
#############

FM 电台想要传输的信息（比如歌名）会被编码成每 8 个字节一组的数据。
这 8 个字节对应 64 个比特，再加上 40 个 “校验比特（Check Bits）”，就构成了 RDS 中的一个 “组（Group）”。
这 104 个比特会被一起发射出去。问题在于，组与组之间并没有任何时间间隔，所以接收机看到的是一串源源不断的比特。
至于从哪一个比特开始数 104 个比特才恰好是一组，就得靠接收机自己去判断了。等讨论到接收端时，我们还会详细介绍编码方式和消息结构。

RDS 使用 BPSK 来无线传输这些比特。回忆一下，我们在 :ref:`modulation-chapter` 章节中学过，BPSK 是一种很简单的数字调制方式，它将 1 和 0 映射到载波的两种相位上。
与许多基于 BPSK 的协议一样，RDS 也使用了差分编码。简单来说，我们用 1 和 0 之间的 *变化* 来表示原始数据中的 1 和 0。
这样一来，哪怕接收时相位差了 180 度也没关系（稍后我们会再讨论这一点）。
RDS 每秒传输 1187.5 个 BPSK 符号，每个符号携带 1 比特的信息，因此它的原始数据率约为 1.2 kbps（包含开销在内）。
这里我们只利用数据包中的循环冗余校验（CRC）来检测是否发生了错误，不进行前向纠错（FEC）。

接下来，我们将这个 BPSK 信号的中心频率上移到 57 kHz，与 FM 广播中的其他信号相加，再一起进行 FM 调制，最后在电台所对应的频率上发射出去。
与大多数其他无线通信系统相比，FM 广播的发射功率大得惊人，最高可达 80 kW！
这也是为什么许多玩 SDR 的人会在天线和 SDR 之间串接一个专门滤除 FM 广播的滤波器（即带阻滤波器），以免 FM 广播干扰到自己想要接收的信号。

以上只是对发射端的简单介绍，等讲到如何接收 RDS 时，我们还会涉及更多细节。

接收端
############

要解调并解码 RDS 信号，我们需要完成以下几个步骤，其中许多步骤就是把发射端所做的事情倒过来做一遍（不用背下来，下面我们会一步一步来）：

#. 将 SDR 调谐到电台的中心频率，接收 FM 广播信号（或者读入一段录制好的 IQ 数据），通常使用 250 kHz 的采样率
#. 使用一种叫做 “正交解调（Quadrature Demodulation）” 的方法对 FM 信号进行解调
#. 将信号的频率下移 57 kHz，使 RDS 信号以 0 Hz 为中心
#. 使用低通滤波器滤除 RDS 以外的所有信号（同时也起到匹配滤波器的作用）
#. 既然已经滤除了高频分量，就可以进行 10 倍抽取，降低后续处理所用的采样率
#. 重采样到 19 kHz，使每个符号的采样点数恰好是一个整数
#. 进行符号同步，本例中使用 Mueller and Muller 算法
#. 使用科斯塔斯环（Costas Loop）进行频率细同步
#. 将 BPSK 信号解调成 1 和 0
#. 进行差分解码，撤销发射端所做的差分编码
#. 将一串 1 和 0 解码成一组组的字节
#. 逐组解析这些字节，得到我们最终想要的信息

看起来步骤还挺多的，对吧？其实 RDS 已经算是最简单的无线数字通信协议之一了。
对于 WiFi 或 5G 这样的现代无线通信协议，哪怕只是粗略介绍一下物理层（PHY）和媒体接入控制层（MAC），都够写一整本教科书了。

接下来让我们看看如何使用 Python 来接收 RDS。我已经用 `这段录制好的 FM 广播信号 <https://github.com/777arc/498x/blob/master/fm_rds_250k_1Msamples.iq?raw=true>`_ 测试过下面的代码。
当然，只要接收到的信噪比足够高，你完全可以用自己接收到的信号试试。将 SDR 调谐到电台的中心频率，以 250 kHz 的采样率进行采样即可。
如果你想让接收到的信号功率尽可能大（比如你在室内），最好用一根长度合适的半波偶极子天线（约 1.5 米长），Pluto 自带的 2.4 GHz 天线在这个频段就不太合适了。
话虽如此，FM 广播的信号实在是太强了。如果你在窗户边上或者室外，哪怕用 Pluto 自带的 2.4 GHz 天线，多半也能收到信号较强的电台。

下面我们将每次给出一小段代码，然后讨论这段代码具体做了什么。在本章末尾，我还会把这些代码放到一起，给出一个完整的例子。

********************************
获取信号
********************************

.. code-block:: python

 import numpy as np
 from scipy.signal import resample_poly, firwin, bilinear, lfilter
 import matplotlib.pyplot as plt

 # 读入信号
 x = np.fromfile('/home/marc/Downloads/fm_rds_250k_1Msamples.iq', dtype=np.complex64)
 sample_rate = 250e3
 center_freq = 99.5e6

这里我们读入了之前录制好的测试信号。录制时我们将中心频率调到了一个信噪比很高的 FM 电台上，采样率为 250 kHz。
别忘了将上面代码中的文件路径改成你实际保存 IQ 文件的路径。
如果你已经可以在 Python 中正常使用自己的 SDR，当然也可以直接接收实时信号。不过我建议你先用一段 `已知能正常解码的 IQ 数据 <https://github.com/777arc/498x/blob/master/fm_rds_250k_1Msamples.iq?raw=true>`_ 把整个程序跑一遍。
在接下来的代码中，我们会一直用 :code:`x` 来存储当前正在处理的信号。

********************************
FM 解调
********************************

.. code-block:: python

 # 正交解调
 x = 0.5 * np.angle(x[0:-1] * np.conj(x[1:])) # 参见 https://wiki.gnuradio.org/index.php/Quadrature_Demod

回忆一下本章开头的内容，我们在频域中将几个信号组合到了一起，再进行 FM 调制，才得到了真正发射到空中的信号。
所以，接收之后的第一步就是把 FM 调制这个过程反过来做一遍。
换句话说，现在我们想要的信息包含在接收信号的 *频率变化* 中，而我们希望解调之后，这些信息体现在信号的 *幅度变化* 上。
注意，虽然我们输入的是一个复数信号，但解调之后得到的却是一个实数信号。

上面这短短的一行 Python 代码到底做了什么呢？
我们取出相邻的两个采样点，将其中一个取共轭，再将两者相乘。接下来，求出每个乘积的相位。就是在求相位的这一步，复数变成了实数。
为了验证这样做确实能把频率变化所携带的信息提取出来，假设我们有一个频率为 :math:`f` 、初始相位任意的单音信号，记为 :math:`e^{j2 \pi (f t + \phi)}` ，其中 :math:`\phi` 表示以周期为单位的初始相位。
在离散时间下，我们用整数 :math:`n` 代替 :math:`t` ，并将频率 :math:`f` 归一化到采样率，上式就变成了 :math:`e^{j2 \pi (f n + \phi)}` 。
将它延迟一个采样点再取共轭，就得到了 :math:`e^{-j2 \pi (f (n-1) + \phi)}` 。
将两者相乘就得到了 :math:`e^{j2 \pi f}` 。有意思的是，我们原本并不知道的 :math:`\phi` 消失了！此时对乘积求相位，得到的就是 :math:`2 \pi f` ，除以 :math:`2 \pi` 就只剩下 :math:`f` 了。
（译者注：上面的推导用后一个采样点的相位减去前一个采样点的相位，而代码中恰好反了过来，得到的相位差变了个符号，最后还乘了一个 0.5。）

FM 还有一个很方便的地方。与调幅（AM）广播不同，接收到的 FM 信号幅度发生变化，并不会改变你听到的音量。

********************************
频移
********************************

.. code-block:: python

 # 频移
 N = len(x)
 f_o = -57e3 # 需要移动的频率
 t = np.arange(N)/sample_rate # 时间向量
 x = x * np.exp(2j*np.pi*f_o*t) # 向下搬移频谱

接下来我们使用在 :ref:`sync-chapter` 章节中学过的乘以 :math:`e^{j2 \pi f_ot}` 的小技巧，将信号的频率下移 57 kHz。
其中，:code:`f_o` 是以 Hz 为单位的频移量，:code:`t` 则是一个时间向量。它是不是从 0 开始并不重要，重要的是相邻两个时间点之间的间隔要等于采样周期（即采样率的倒数）。
顺便提一下，由于输入的是实数信号，正负频率的部分是共轭对称的，所以这里用 -57 kHz 或者 +57 kHz 都能把 RDS 信号搬到 0 Hz 处。

********************************
通过滤波分离出 RDS 信号
********************************

.. code-block:: python

 # 低通滤波器
 taps = firwin(numtaps=101, cutoff=7.5e3, fs=sample_rate)
 x = np.convolve(x, taps, 'valid')

现在我们要把 RDS 以外的信号都滤除。既然已经把 RDS 信号搬到了 0 Hz 处，自然就该用低通滤波器了。
我们使用 :code:`firwin()` 来设计一个 FIR 滤波器（即求出滤波器抽头），只需要告诉它我们想要多少个抽头，以及截止频率是多少。
由于这里的截止频率是以 Hz 为单位的，我们还需要将采样率告诉 :code:`firwin()` 。
得到的低通滤波器在频域中是对称的，所以它的抽头都是实数。接下来，我们只需将信号与这组抽头进行卷积即可。
这里选择 :code:`'valid'` 是为了去掉卷积造成的边缘效应。其实在这个例子中影响不大，毕竟我们输入的信号这么长，哪怕两头有几个奇怪的采样点也无伤大雅。

顺便提一下，为了更好地说明匹配滤波的概念，以后我会把上面这个滤波器换成一个真正的匹配滤波器（我记得 RDS 用的是根升余弦滤波器）。
不过，我用 :code:`firwin()` 设计的这个滤波器和 GNU Radio 中真正的匹配滤波器得到了相同的错误率，看来这里对滤波器的要求并没有那么严格。

********************************
10 倍抽取
********************************

.. code-block:: python

 # 经过滤波后就不用担心混叠了，这里进行 10 倍抽取
 x = x[::10]
 sample_rate = 25e3

如果滤波之后信号的带宽只剩下原来的一小部分，就可以考虑进行抽取（Decimation）了。
比如在这个例子中，最初 *实数* 信号的带宽为 125 kHz，而我们只保留了其中的 7.5 kHz。
回忆一下，在 :ref:`sampling-chapter` 章节开头，我们学习了奈奎斯特采样率的概念。对于一个带限信号，只要以其最高频率的两倍进行采样，就可以保留信号中的全部信息。
经过刚才的低通滤波器后，最高频率大约为 7.5 kHz，也就是说采样率只需要达到 15 kHz 就够了。
保险起见，我们稍微留点余量，将新的采样率设为 25 kHz（稍后你会发现，这个值用起来还挺方便的）。

从 250 kHz 降到 25 kHz 很简单，每 10 个采样点保留 1 个就可以了。
你可能会觉得有些奇怪，我们一口气扔掉了 90% 的采样点，难道不会丢失信息吗？
如果你回过头去看一下 :ref:`sampling-chapter` 章节，就会发现我们并没有丢失想要的信息。因为在抽取之前，我们已经通过滤波降低了信号的最高频率，也就缩小了信号的带宽。前面的低通滤波器在这里恰好起到了抗混叠滤波器的作用。

单从代码来看，这可能是所有步骤中最简单的一步了。不过，可别忘了把 :code:`sample_rate` 这个变量也改成新的采样率。

********************************
重采样到 19 kHz
********************************

.. code-block:: python

 # 重采样到 19 kHz
 x = resample_poly(x, 19, 25) # 上采样倍数、下采样倍数
 sample_rate = 19e3

在 :ref:`pulse-shaping-chapter` 章节中，我们已经对 “每个符号的采样点数” 这个概念有了比较深入的了解，也知道了当它恰好是个整数时，我们可以省不少事（当然，非整数也可以，只是用起来不太方便）。
前面提到过，RDS 每秒传输 1187.5 个 BPSK 符号。如果继续沿用刚才 25 kHz 的采样率，那么每个符号就有 21.052631579 个采样点（如果没想明白这个数是怎么来的，先停下来算一算）。
所以我们希望找到一个恰好是 1187.5 Hz 整数倍的采样率。这个采样率又不能太低，否则就没法 “装下” 整个信号了。
上一小节中我们算过，采样率至少得有 15 kHz，选 25 kHz 只是为了多留一些余量。

到底该重采样到多少呢？我们可以从希望每个符号有多少个采样点反推回去。
假设每个符号有 10 个采样点，符号速率 1187.5 乘以 10，得到的采样率是 11.875 kHz，可惜还不满足奈奎斯特采样定理。
那 13 个采样点呢？1187.5 乘以 13 等于 15437.5 Hz，倒是超过 15 kHz 了，但是这个数看着实在有些别扭。
干脆往上找一个 2 的整数次幂试试，也就是每个符号 16 个采样点。1187.5 乘以 16，恰好是 19 kHz！
真有这么巧吗？其实在设计 RDS 协议时就已经考虑到了这一点。

为了将采样率从 25 kHz 变为 19 kHz，我们使用 :code:`resample_poly()` 函数。它先对信号进行整数倍的上采样，滤波后再进行整数倍的下采样。
这里很方便的一点是，我们不用把 19000 和 25000 这两个数传进去，用 19 和 25 就可以了。
如果刚才选的是每个符号 13 个采样点，也就是 15437.5 Hz 的采样率，那么传给 :code:`resample_poly()` 的两个整数就得是 247 和 400 了，换算起来要麻烦一些。

再提醒一次，做完任何改变采样率的操作后，都要记得更新 :code:`sample_rate` 这个变量。

***********************************
定时同步（符号同步）
***********************************

.. code-block:: python

 # 使用同步章节中的方法进行符号同步
 samples = x # 为了和同步章节中的变量名保持一致
 samples_interpolated = resample_poly(samples, 32, 1) # 这里随手选了 32 作为插值倍数，看起来效果比 16 要好一些
 sps = 16
 mu = 0.01 # 采样相位的初始估计值
 out = np.zeros(len(samples) + 10, dtype=np.complex64)
 out_rail = np.zeros(len(samples) + 10, dtype=np.complex64) # 保存判决结果，每次迭代需要用到当前值和之前的两个值
 i_in = 0 # 输入采样点序号
 i_out = 2 # 输出采样点序号（让前两个输出为 0）
 while i_out < len(samples) and i_in+32 < len(samples):
     out[i_out] = samples_interpolated[i_in*32 + int(mu*32)] # 取出我们认为 “最佳” 的那个采样点
     out_rail[i_out] = int(np.real(out[i_out]) > 0) + 1j*int(np.imag(out[i_out]) > 0)
     x = (out_rail[i_out] - out_rail[i_out-2]) * np.conj(out[i_out-1])
     y = (out[i_out] - out[i_out-2]) * np.conj(out_rail[i_out-1])
     mm_val = np.real(y - x)
     mu += sps + 0.01*mm_val
     i_in += int(np.floor(mu)) # 向下取整，因为要用来做索引
     mu = mu - np.floor(mu) # 去掉 mu 的整数部分
     i_out += 1 # 输出采样点序号加 1
 x = out[2:i_out] # 去掉开头的两个采样点，以及从 i_out 开始还没有填过数据的部分

终于可以进行符号同步了！这里我们直接使用了 :ref:`sync-chapter` 章节中实现 Mueller and Muller 时钟恢复算法的那段代码。如果你想了解它的工作原理，可以回过头去看一下那一章。
根据前面的计算，我们将每个符号的采样点数（:code:`sps` ）设为 16。我试了一下，发现更新 :code:`mu` 时，将 :code:`mm_val` 前面的系数设为 0.01 效果还不错。
现在应该是每个符号只输出一个采样点了，也就是说，我们得到的是一个个 “软符号（Soft Symbols）”，只不过此时可能还存在频偏。
让我们把这些采样点画在星座图上，做成一个动画，看看得到的到底是不是 BPSK 符号（由于存在频偏，星座图会旋转）：

.. image:: ../_images/constellation-animated.gif
   :scale: 80 %
   :align: center
   :alt: 尚未进行频率细同步时，BPSK 星座图随时间旋转的动画。

如果你使用的是自己接收到的 FM 信号，而到了这一步还看不到两簇明显分开的复数采样点，那么要么是上面的符号同步没有成功，要么是之前的某一步出了问题。
其实你并不需要把星座图做成动画，但画图时千万别一股脑儿把所有采样点都画上去，否则你看到的就只是一个圆了。
试试每次只画 100 或 200 个采样点，这样哪怕它们一直在转，你也更容易看出它们到底有没有分成两簇。

（译者注：如果你是逐段运行代码的，记得像章末的完整示例那样，在这里加上一行 :code:`sample_rate /= 16` 。现在每个符号只有 1 个采样点，采样率也就从 19 kHz 变成了 1187.5 Hz。）

********************************
使用科斯塔斯环进行频率细同步
********************************

.. code-block:: python

 # 频率细同步
 samples = x # 为了和同步章节中的变量名保持一致
 N = len(samples)
 phase = 0
 freq = 0
 # 调整下面这两个参数可以改变反馈环路的响应速度（也会影响稳定性）
 alpha = 8.0
 beta = 0.02
 out = np.zeros(N, dtype=np.complex64)
 freq_log = []
 for i in range(N):
     out[i] = samples[i] * np.exp(-1j*phase) # 根据估计出的相位偏移量，反向旋转输入的采样点
     error = np.real(out[i]) * np.imag(out[i]) # 二阶科斯塔斯环（例如用于 BPSK）的误差计算公式

     # 更新环路状态（重新计算相位和频偏）
     freq += (beta * error)
     freq_log.append(freq * sample_rate / (2*np.pi)) # 将角频率换算成 Hz，方便记录
     phase += freq + (alpha * error)

     # 可选步骤：将相位限制在 0 到 2π 之间，回忆一下相位每隔 2π 就会回到原点
     while phase >= 2*np.pi:
         phase -= 2*np.pi
     while phase < 0:
         phase += 2*np.pi
 x = out

同样，我们直接借用 :ref:`sync-chapter` 章节中用于频率细同步的 Python 代码。
这里使用科斯塔斯环（Costas Loop）来消除残余的频偏，同时让 Q 分量尽可能接近 0，这样 BPSK 的两个星座点就会对齐到实轴（I 轴）上。
假设你的科斯塔斯环已经调好了，那么 Q 分量中剩下的那点东西多半就是信号中的噪声了。
让我们把频率同步后的星座图也做成和上面一样的动画看看（这下不转了！）：

.. image:: ../_images/constellation-animated-postcostas.gif
   :scale: 80 %
   :align: center
   :alt: 使用科斯塔斯环进行频率同步的过程。

另外，我们还可以通过观察估计出来的频偏随时间的变化，来看看科斯塔斯环是如何工作的（注意上面代码中我们是如何记录频偏的）。
下图中标出的频偏大约为 13 Hz。这可能是因为发射机的本振（LO）不够准，也可能是接收机的本振不够准（更有可能是接收机）。
如果你用的是自己的 FM 信号，可能需要稍微调整一下 :code:`alpha` 和 :code:`beta` ，直到得到一条和下图差不多的曲线。
理想情况下，它应该能很快完成同步（比如只用几百个符号），之后一直保持同步，并且尽可能少地振荡。
请注意，下图中达到稳态之后的那些起伏是频率抖动（Jitter），并不是环路在振荡。

（译者注：这张图沿用了早期版本的结果。符号同步之后，如果仍然按照 19 kHz 的采样率来换算频偏，图中纵轴上的数值就会是实际频偏的 16 倍。）

.. image:: images/freq_error_zh.svg
   :scale: 40 %
   :align: center
   :alt: 科斯塔斯环进行频率同步的过程中，估计出的频偏随时间的变化。

********************************
BPSK 解调
********************************

.. code-block:: python

 # BPSK 解调
 bits = (np.real(x) > 0).astype(int) # 1 和 0

到了这一步，对 BPSK 进行解调就非常简单了。
回忆一下，现在每个采样点都代表一个软符号，所以我们只需要看一下每个采样点的实部在 0 的哪一侧就行了。
调用 :code:`.astype(int)` 只是为了将布尔值数组转换为整数数组。
你可能想问，实部大于 0 到底代表 1 还是 0 呢？看完下一步你就会发现，哪个都行！

********************************
差分解码
********************************

.. code-block:: python

 # 差分解码，这样即使 BPSK 星座图在我们没察觉的情况下旋转了 180 度也没关系
 bits = (bits[1:] - bits[0:-1]) % 2
 bits = bits.astype(np.uint8) # 供解码器使用

发射端在生成 BPSK 信号时使用了差分编码。
也就是说，如果原始数据中的某个比特是 1，那么编码后的比特就要从 1 变成 0，或者从 0 变成 1。如果原始比特是 0，则保持不变。
这样做的好处在于，哪怕接收 BPSK 信号时星座图旋转了 180 度，我们也不用担心。
因为现在无论我们把实部大于 0 还是小于 0 的点当作 1，都不会影响解码的结果。我们只关心相邻的两个比特有没有发生变化。
也许直接看一个例子会更容易理解。下面是前 10 个符号在差分解码前后的对比：

.. code-block:: python

 [1 1 1 1 0 1 0 0 1 1] # 差分解码前
 [- 0 0 0 1 1 1 0 1 0] # 差分解码后

********************************
RDS 解码
********************************

我们终于得到了一串比特，接下来就可以看看这些 1 和 0 到底是什么意思了！
下面这一大段代码的作用就是把刚才得到的 1 和 0 解码成一组组的字节。如果我们之前自己实现过 RDS 的发射端，这部分理解起来就会容易得多。
现在你只需要知道，RDS 的每一组有 13 个字节，其中 8 个字节用来携带数据，剩下的 5 个字节用于校验和同步（这里会用到所谓的 “偏移字（Offset Word）”）。
下一步负责解析数据的程序用不到这 5 个字节，所以我们只输出那 8 个数据字节。
这段代码的输入是上面得到的一串 1 和 0（一个类型为 :code:`uint8` 的一维数组），输出则是一个列表，列表中的每个元素又是一组 8 个字节的数据。
这样一来，下一步就可以很方便地遍历这个列表，每次处理其中的 8 个字节。

下面的代码大部分都在做两件事，即同步（注意，这里已经到了字节层面，和刚才的符号同步是两回事）和检错。
具体来说，每组 104 个比特分为 4 个块，每块包含 16 个数据比特和 10 个校验比特。接收机利用 CRC 判断每个块有没有出错。
每接收 50 个块，我们就统计一下其中有多少个块接收错误。如果超过 35 个，就认为已经失去同步，需要重新进行同步。
这里使用的是 10 比特的 CRC，生成多项式为 :math:`x^{10}+x^8+x^7+x^5+x^4+x^3+1` 。
看到代码中将 :code:`reg` 与 :code:`0x5B9` 进行异或运算的地方了吗？把 :code:`0x5B9` 写成二进制，得到的恰好就是这个多项式的各项系数。
在 Python 中，按位与、或、非、异或对应的运算符分别是 :code:`& | ~ ^` ，和 C++ 完全一样。
同样，:code:`x << y` 表示将 x 左移 y 位（相当于将 x 乘以 :code:`2**y` ），:code:`x >> y` 表示将 x 右移 y 位（相当于将 x 除以 :code:`2**y` 后向下取整）。

请注意，你 **完全不需要** 逐行读懂下面的代码，甚至一行都不看也没关系，尤其是当你学习 DSP 和 SDR 的兴趣主要在物理层（PHY）时。毕竟这里做的事情已经 *不属于* 信号处理了。
这段代码只是实现了一个 RDS 解码器，其中几乎没有什么代码能直接拿去解码其他协议，因为它实在是太依赖 RDS 本身的设计了。
如果读到这里你已经有些累了，尽管跳过下面这一大段代码好了。说白了，它就是用一种挺复杂的方式完成了一件挺简单的事情。

.. code-block:: python

 # 常量
 syndrome = [383, 14, 303, 663, 748]
 offset_pos = [0, 1, 2, 3, 2]
 offset_word = [252, 408, 360, 436, 848]

 # 参见标准第 64 页的附录 B
 def calc_syndrome(x, mlen):
     reg = 0
     plen = 10
     for ii in range(mlen, 0, -1):
         reg = (reg << 1) | ((x >> (ii-1)) & 0x01)
         if (reg & (1 << plen)):
             reg = reg ^ 0x5B9
     for ii in range(plen, 0, -1):
         reg = reg << 1
         if (reg & (1 << plen)):
             reg = reg ^ 0x5B9
     return reg & ((1 << plen) - 1) # 取出 reg 的低 plen 位

 # 初始化循环中会用到的各个变量
 synced = False
 presync = False

 wrong_blocks_counter = 0
 blocks_counter = 0
 group_good_blocks_counter = 0

 reg = np.uint32(0) # 在原来的 C++ 代码中用的是 unsigned long（64 位），这里用 NumPy 的 uint64 做位运算时遇到了问题，不过我想这个值也用不着那么多位
 lastseen_offset_counter = 0
 lastseen_offset = 0

 # 同步过程见标准第 66 页的附录 C
 bytes_out = []
 for i in range(len(bits)):
     # C++ 代码中没有初始化 reg，所以一开始它的值是随机的，这里我们将各位都初始化为 0
     # 原来的类型也是 unsigned long，不过它的值似乎从来没有接近过上限
     # 每个比特要么是 0，要么是 1
     reg = np.bitwise_or(np.left_shift(reg, 1), bits[i]) # reg 中保留了最近收到的 26 个 RDS 比特，这里用到的两个操作都是按位运算
     if not synced:
         reg_syndrome = calc_syndrome(reg, 26)
         for j in range(5):
             if reg_syndrome == syndrome[j]:
                 if not presync:
                     lastseen_offset = j
                     lastseen_offset_counter = i
                     presync = True
                 else:
                     if offset_pos[lastseen_offset] >= offset_pos[j]:
                         block_distance = offset_pos[j] + 4 - offset_pos[lastseen_offset]
                     else:
                         block_distance = offset_pos[j] - offset_pos[lastseen_offset]
                     if (block_distance*26) != (i - lastseen_offset_counter):
                         presync = False
                     else:
                         print('已完成同步')
                         wrong_blocks_counter = 0
                         blocks_counter = 0
                         block_bit_counter = 0
                         block_number = (j + 1) % 4
                         group_assembly_started = False
                         synced = True
             break # 找到对应的校正子（Syndrome）后就不必继续循环了

     else: # 已同步
         # 等待 26 个比特进入缓冲区
         if block_bit_counter < 25:
             block_bit_counter += 1
         else:
             good_block = False
             dataword = (reg >> 10) & 0xffff
             block_calculated_crc = calc_syndrome(dataword, 16)
             checkword = reg & 0x3ff
             if block_number == 2: # 单独处理偏移字为 C 或 C' 的情况
                 block_received_crc = checkword ^ offset_word[block_number]
                 if (block_received_crc == block_calculated_crc):
                     good_block = True
                 else:
                     block_received_crc = checkword ^ offset_word[4]
                     if (block_received_crc == block_calculated_crc):
                         good_block = True
                     else:
                         wrong_blocks_counter += 1
                         good_block = False
             else:
                 block_received_crc = checkword ^ offset_word[block_number] # 按位异或
                 if block_received_crc == block_calculated_crc:
                     good_block = True
                 else:
                     wrong_blocks_counter += 1
                     good_block = False

             # CRC 校验完毕
             if block_number == 0 and good_block:
                 group_assembly_started = True
                 group_good_blocks_counter = 1
                 group = bytearray(8) # 8 个字节，初始值均为 0
             if group_assembly_started:
                 if not good_block:
                     group_assembly_started = False
                 else:
                     # 接收到的原始 RDS 数据包含 8 个信息字节，后面附带的 4 个 RDS 偏移字符 ABCD/ABcD/EEEE（美国）在这里略去
                     # RDS 信息字
                     # block_number 的取值为 0、1、2、3，所以可以这样依次填入 8 个字节
                     group[block_number*2] = (dataword >> 8) & 255
                     group[block_number*2+1] = dataword & 255
                     group_good_blocks_counter += 1
                     #print('group_good_blocks_counter:', group_good_blocks_counter)
                 if group_good_blocks_counter == 5:
                     #print(group)
                     bytes_out.append(group) # 列表中的每个元素都包含 8 个字节
             block_bit_counter = 0
             block_number = (block_number + 1) % 4
             blocks_counter += 1
             if blocks_counter == 50:
                 if wrong_blocks_counter > 35: # 这么多块都出错了，肯定是失去同步了
                     print(f"失去同步（共 {blocks_counter} 个块，其中 {wrong_blocks_counter} 个出错）")
                     synced = False
                     presync = False
                 else:
                     print(f"保持同步（共 {blocks_counter} 个块，其中 {wrong_blocks_counter} 个出错）")
                 blocks_counter = 0
                 wrong_blocks_counter = 0

下面是解码时的一段输出。可以看到，在这个例子中我们很快就完成了同步，后来不知什么原因又丢失了几次同步，不过这并没有妨碍我们解析出所有的数据，稍后你就能看到结果。
如果你使用的是前面提供下载的那个包含 100 万个采样点的文件，那么你只会看到下面的前几行。
至于解码得到的那些字节，取决于你怎么显示它们，看起来可能就是一堆随机的数字或者字符。下一步我们就要把它们解析成能看懂的信息了！

.. code-block:: console

 已完成同步
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 1 个出错）
 保持同步（共 50 个块，其中 5 个出错）
 保持同步（共 50 个块，其中 26 个出错）
 失去同步（共 50 个块，其中 50 个出错）
 已完成同步
 保持同步（共 50 个块，其中 3 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 0 个出错）
 保持同步（共 50 个块，其中 2 个出错）
 保持同步（共 50 个块，其中 1 个出错）
 保持同步（共 50 个块，其中 20 个出错）
 失去同步（共 50 个块，其中 47 个出错）
 已完成同步
 保持同步（共 50 个块，其中 32 个出错）

********************************
RDS 数据解析
********************************

有了这些每组 8 个字节的数据，我们就可以从中提取出最终能看懂的信息了。
这个过程叫做解析（Parsing）。和上一小节中的解码器一样，这里也只是在实现 RDS 协议，具体怎么实现的并不需要深究。
好在如果不算开头定义的那两张表，其实也没几行代码。这两张表分别用来查找 FM 电台的节目类型和覆盖区域。

如果你对这段代码的工作原理感兴趣，我再多解释几句。
RDS 中的消息分为 A 和 B 两个版本，版本不同，解析方式也有所不同。代码中我们通过第二个 16 位字（:code:`group_1` ）中从右往左数的第 12 个比特来区分 A 和 B。
此外，RDS 中还有不同的 “组类型（Group Type）”，你可以将其理解为消息类型。
在这个例子中，我们只解析类型为 2 的消息，因为它携带了我们最感兴趣的广播文本（RadioText，RT），也就是你在车载收音机的屏幕上看到的那一串滚动显示的文字。
当然，我们仍然可以解析出节目类型和覆盖区域，因为每条消息中都包含这些信息。

注意，:code:`radiotext` 初始时填满了空格。随着我们解析出一个又一个字节，里面的文字才会一点点地被填上去。
当收到的广播文本 A/B 标志位（:code:`radiotext_AB_flag` ）发生变化时，我们又会将它全部重置为空格。
如果你想知道还有哪些消息类型，这里有一个列表：:code:`["BASIC", "PIN/SL", "RT", "AID", "CT", "TDC", "IH", "RP", "TMC", "EWS", "EON"]` 。
其中的 “RT” 就是广播文本，也是我们在这里唯一解码的消息类型。GNU Radio 中的 RDS 模块还会解码 “BASIC” 消息，不过对于我用来测试的这几个电台，其中并没有什么有意思的信息，反倒会让下面的代码多出不少行。

.. code-block:: python

 # RBDS 标准附录 F 中的表 F.1（北美）和表 F.2（欧洲）
 #              欧洲                  北美
 pty_table = [["未定义",             "未定义"],
              ["新闻",               "新闻"],
              ["时事",               "资讯"],
              ["资讯",               "体育"],
              ["体育",               "谈话节目"],
              ["教育",               "摇滚乐"],
              ["戏剧",               "经典摇滚"],
              ["文化",               "成人流行金曲"],
              ["科学",               "轻摇滚"],
              ["综合节目",           "流行金曲榜（Top 40）"],
              ["流行音乐",           "乡村音乐"],
              ["摇滚乐",             "怀旧金曲"],
              ["轻音乐",             "舒缓音乐"],
              ["轻古典音乐",         "怀旧音乐"],
              ["严肃古典音乐",       "爵士乐"],
              ["其他音乐",           "古典音乐"],
              ["天气",               "节奏布鲁斯"],
              ["财经",               "柔和节奏布鲁斯"],
              ["儿童节目",           "语言节目"],
              ["社会话题",           "宗教音乐"],
              ["宗教",               "宗教谈话节目"],
              ["听众热线",           "主持人节目"],
              ["旅行",               "公共广播"],
              ["休闲",               "校园广播"],
              ["爵士乐",             "西班牙语谈话节目"],
              ["乡村音乐",           "西班牙语音乐"],
              ["本国音乐",           "嘻哈音乐"],
              ["怀旧金曲",           "未分配"],
              ["民间音乐",           "未分配"],
              ["纪录片",             "天气"],
              ["警报测试",           "紧急广播测试"],
              ["警报",               "紧急广播"]]
 pty_locale = 1 # 如果在欧洲，将它设为 0，使用第一列

 # 参见标准第 72 页附录 D 中的表 D.2
 coverage_area_codes = ["本地",
                        "国际",
                        "全国",
                        "跨地区",
                        "区域 1",
                        "区域 2",
                        "区域 3",
                        "区域 4",
                        "区域 5",
                        "区域 6",
                        "区域 7",
                        "区域 8",
                        "区域 9",
                        "区域 10",
                        "区域 11",
                        "区域 12"]

 radiotext_AB_flag = 0
 radiotext = [' ']*65
 first_time = True
 for group in bytes_out:
     group_0 = group[1] | (group[0] << 8)
     group_1 = group[3] | (group[2] << 8)
     group_2 = group[5] | (group[4] << 8)
     group_3 = group[7] | (group[6] << 8)

     group_type = (group_1 >> 12) & 0xf # 各个组类型的含义如下，我们这里只解码 RT，也就是广播文本：["BASIC", "PIN/SL", "RT", "AID", "CT", "TDC", "IH", "RP", "TMC", "EWS", "___", "___", "___", "___", "EON", "___"]
     AB = (group_1 >> 11 ) & 0x1 # 1 表示 B，0 表示 A

     #print("group_type:", group_type) # 相当于消息类型，我在自己录制的信号中只看到了类型 0 和 2
     #print("AB:", AB)

     program_identification = group_0     # "PI"

     program_type = (group_1 >> 5) & 0x1f # "PTY"
     pty = pty_table[program_type][pty_locale]

     pi_area_coverage = (program_identification >> 8) & 0xf
     coverage_area = coverage_area_codes[pi_area_coverage]

     pi_program_reference_number = program_identification & 0xff # 就是一个整数

     if first_time:
         print("节目类型（PTY）", pty)
         print("节目编号", pi_program_reference_number)
         print("覆盖区域", coverage_area)
         first_time = False

     if group_type == 2:
         # 广播文本的 A/B 标志位翻转时，清空当前的广播文本
         if radiotext_AB_flag != ((group_1 >> 4) & 0x01):
             radiotext = [' ']*65
         radiotext_AB_flag = (group_1 >> 4) & 0x01
         text_segment_address_code = group_1 & 0x0f
         if AB:
             radiotext[text_segment_address_code * 2    ] = chr((group_3 >> 8) & 0xff)
             radiotext[text_segment_address_code * 2 + 1] = chr(group_3        & 0xff)
         else:
             radiotext[text_segment_address_code *4     ] = chr((group_2 >> 8) & 0xff)
             radiotext[text_segment_address_code * 4 + 1] = chr(group_2        & 0xff)
             radiotext[text_segment_address_code * 4 + 2] = chr((group_3 >> 8) & 0xff)
             radiotext[text_segment_address_code * 4 + 3] = chr(group_3        & 0xff)
         print(''.join(radiotext))
     else:
         pass
         #print("暂不支持的组类型", group_type)

下面是解析某个 FM 电台的 RDS 数据所得到的输出。
你可以看到，要接收好几条消息才能拼出一串完整的广播文本。每隔一段时间，这串文字就会被清空，然后再从头开始拼。
如果你使用的是下载的那个包含 100 万个采样点的文件，就只能看到下面的前几行了。

.. code-block:: console

 节目类型（PTY） 流行金曲榜（Top 40）
 节目编号 29
 覆盖区域 区域 4
             ing.
             ing. Upb
             ing. Upbeat.
             ing. Upbeat. Rea

 WAY-
 WAY-FM U
 WAY-FM Uplif
 WAY-FM Uplifting
 WAY-FM Uplifting. Up
 WAY-FM Uplifting. Upbeat
 WAY-FM Uplifting. Upbeat. Re

 WayF
 WayFM Up
 WayFM Uplift
 WayFM Uplifting.
 WayFM Uplifting. Upb
 WayFM Uplifting. Upbeat.
 WayFM Uplifting. Upbeat. Rea



********************************
总结与完整代码
********************************

恭喜你，搞定了！把上面各个小节中的代码放在一起，就得到了下面这段完整的代码。
你可以直接使用 `这段用来测试的 FM 广播信号 <https://github.com/777arc/498x/blob/master/fm_rds_250k_1Msamples.iq?raw=true>`_ 来运行它。
当然，只要信噪比足够高，你也可以使用自己接收到的信号，将中心频率调到电台所在的频率，采样率设为 250 kHz 即可。
如果你发现需要对代码做一些调整才能用它处理自己录制的信号，或者用 SDR 实时接收的信号，欢迎告诉我你改了哪些地方。你可以直接在 `本书的 GitHub 页面 <https://github.com/777arc/PySDR>`_ 提交一个 Pull Request。
你还可以看看 `我当初编写本章时使用的代码 <https://github.com/777arc/PySDR/blob/master/figure-generating-scripts/rds_demo.py>`_ ，里面有几十处为了调试而加上的绘图和打印语句。
最后，如果你想直接在浏览器里运行这个版本，可以 `用 marimo 笔记本打开它 <../../marimo/rds_demo.html>`_ ，连 FM 广播信号都会自动帮你下载好，什么都不用安装。

.. raw:: html

   <details>
   <summary>完整代码</summary>

.. code-block:: python

 import numpy as np
 from scipy.signal import resample_poly, firwin, bilinear, lfilter
 import matplotlib.pyplot as plt

 # 读入信号
 x = np.fromfile('/your/path/fm_rds_250k_1Msamples.iq', dtype=np.complex64)
 sample_rate = 250e3
 center_freq = 99.5e6

 # 正交解调
 x = 0.5 * np.angle(x[0:-1] * np.conj(x[1:])) # 参见 https://wiki.gnuradio.org/index.php/Quadrature_Demod

 # 频移
 N = len(x)
 f_o = -57e3 # 需要移动的频率
 t = np.arange(N)/sample_rate # 时间向量
 x = x * np.exp(2j*np.pi*f_o*t) # 向下搬移频谱

 # 低通滤波器
 taps = firwin(numtaps=101, cutoff=7.5e3, fs=sample_rate)
 x = np.convolve(x, taps, 'valid')

 # 经过滤波后就不用担心混叠了，这里进行 10 倍抽取
 x = x[::10]
 sample_rate = 25e3

 # 重采样到 19 kHz
 x = resample_poly(x, 19, 25) # 上采样倍数、下采样倍数
 sample_rate = 19e3

 # 使用同步章节中的方法进行符号同步
 samples = x # 为了和同步章节中的变量名保持一致
 samples_interpolated = resample_poly(samples, 32, 1) # 这里随手选了 32 作为插值倍数
 sps = 16
 mu = 0.01 # 采样相位的初始估计值
 out = np.zeros(len(samples) + 10, dtype=np.complex64)
 out_rail = np.zeros(len(samples) + 10, dtype=np.complex64) # 保存判决结果，每次迭代需要用到当前值和之前的两个值
 i_in = 0 # 输入采样点序号
 i_out = 2 # 输出采样点序号（让前两个输出为 0）
 while i_out < len(samples) and i_in+32 < len(samples):
     out[i_out] = samples_interpolated[i_in*32 + int(mu*32)] # 取出我们认为 “最佳” 的那个采样点
     out_rail[i_out] = int(np.real(out[i_out]) > 0) + 1j*int(np.imag(out[i_out]) > 0)
     x = (out_rail[i_out] - out_rail[i_out-2]) * np.conj(out[i_out-1])
     y = (out[i_out] - out[i_out-2]) * np.conj(out_rail[i_out-1])
     mm_val = np.real(y - x)
     mu += sps + 0.01*mm_val
     i_in += int(np.floor(mu)) # 向下取整，因为要用来做索引
     mu = mu - np.floor(mu) # 去掉 mu 的整数部分
     i_out += 1 # 输出采样点序号加 1
 x = out[2:i_out] # 去掉开头的两个采样点，以及从 i_out 开始还没有填过数据的部分

 # 现在的采样率应该是 1187.5 Hz
 sample_rate /= 16

 # 频率细同步
 samples = x # 为了和同步章节中的变量名保持一致
 N = len(samples)
 phase = 0
 freq = 0
 # 调整下面这两个参数可以改变反馈环路的响应速度（也会影响稳定性）
 alpha = 8.0
 beta = 0.02
 out = np.zeros(N, dtype=np.complex64)
 freq_log = []
 for i in range(N):
     out[i] = samples[i] * np.exp(-1j*phase) # 根据估计出的相位偏移量，反向旋转输入的采样点
     error = np.real(out[i]) * np.imag(out[i]) # 二阶科斯塔斯环（例如用于 BPSK）的误差计算公式

     # 更新环路状态（重新计算相位和频偏）
     freq += (beta * error)
     freq_log.append(freq * sample_rate / (2*np.pi)) # 将角频率换算成 Hz，方便记录
     phase += freq + (alpha * error)

     # 可选步骤：将相位限制在 0 到 2π 之间，回忆一下相位每隔 2π 就会回到原点
     while phase >= 2*np.pi:
         phase -= 2*np.pi
     while phase < 0:
         phase += 2*np.pi
 x = out

 # BPSK 解调
 bits = (np.real(x) > 0).astype(int) # 1 和 0

 # 差分解码，这样即使 BPSK 星座图在我们没察觉的情况下旋转了 180 度也没关系
 bits = (bits[1:] - bits[0:-1]) % 2
 bits = bits.astype(np.uint8) # 供解码器使用

 ###########
 # 解码器  #
 ###########

 # 常量
 syndrome = [383, 14, 303, 663, 748]
 offset_pos = [0, 1, 2, 3, 2]
 offset_word = [252, 408, 360, 436, 848]

 # 参见标准第 64 页的附录 B
 def calc_syndrome(x, mlen):
     reg = 0
     plen = 10
     for ii in range(mlen, 0, -1):
         reg = (reg << 1) | ((x >> (ii-1)) & 0x01)
         if (reg & (1 << plen)):
             reg = reg ^ 0x5B9
     for ii in range(plen, 0, -1):
         reg = reg << 1
         if (reg & (1 << plen)):
             reg = reg ^ 0x5B9
     return reg & ((1 << plen) - 1) # 取出 reg 的低 plen 位

 # 初始化循环中会用到的各个变量
 synced = False
 presync = False

 wrong_blocks_counter = 0
 blocks_counter = 0
 group_good_blocks_counter = 0

 reg = np.uint32(0) # 在原来的 C++ 代码中用的是 unsigned long（64 位），这里用 NumPy 的 uint64 做位运算时遇到了问题，不过我想这个值也用不着那么多位
 lastseen_offset_counter = 0
 lastseen_offset = 0

 # 同步过程见标准第 66 页的附录 C
 bytes_out = []
 for i in range(len(bits)):
     # C++ 代码中没有初始化 reg，所以一开始它的值是随机的，这里我们将各位都初始化为 0
     # 原来的类型也是 unsigned long，不过它的值似乎从来没有接近过上限
     # 每个比特要么是 0，要么是 1
     reg = np.bitwise_or(np.left_shift(reg, 1), bits[i]) # reg 中保留了最近收到的 26 个 RDS 比特，这里用到的两个操作都是按位运算
     if not synced:
         reg_syndrome = calc_syndrome(reg, 26)
         for j in range(5):
             if reg_syndrome == syndrome[j]:
                 if not presync:
                     lastseen_offset = j
                     lastseen_offset_counter = i
                     presync = True
                 else:
                     if offset_pos[lastseen_offset] >= offset_pos[j]:
                         block_distance = offset_pos[j] + 4 - offset_pos[lastseen_offset]
                     else:
                         block_distance = offset_pos[j] - offset_pos[lastseen_offset]
                     if (block_distance*26) != (i - lastseen_offset_counter):
                         presync = False
                     else:
                         print('已完成同步')
                         wrong_blocks_counter = 0
                         blocks_counter = 0
                         block_bit_counter = 0
                         block_number = (j + 1) % 4
                         group_assembly_started = False
                         synced = True
             break # 找到对应的校正子（Syndrome）后就不必继续循环了

     else: # 已同步
         # 等待 26 个比特进入缓冲区
         if block_bit_counter < 25:
             block_bit_counter += 1
         else:
             good_block = False
             dataword = (reg >> 10) & 0xffff
             block_calculated_crc = calc_syndrome(dataword, 16)
             checkword = reg & 0x3ff
             if block_number == 2: # 单独处理偏移字为 C 或 C' 的情况
                 block_received_crc = checkword ^ offset_word[block_number]
                 if (block_received_crc == block_calculated_crc):
                     good_block = True
                 else:
                     block_received_crc = checkword ^ offset_word[4]
                     if (block_received_crc == block_calculated_crc):
                         good_block = True
                     else:
                         wrong_blocks_counter += 1
                         good_block = False
             else:
                 block_received_crc = checkword ^ offset_word[block_number] # 按位异或
                 if block_received_crc == block_calculated_crc:
                     good_block = True
                 else:
                     wrong_blocks_counter += 1
                     good_block = False

             # CRC 校验完毕
             if block_number == 0 and good_block:
                 group_assembly_started = True
                 group_good_blocks_counter = 1
                 group = bytearray(8) # 8 个字节，初始值均为 0
             if group_assembly_started:
                 if not good_block:
                     group_assembly_started = False
                 else:
                     # 接收到的原始 RDS 数据包含 8 个信息字节，后面附带的 4 个 RDS 偏移字符 ABCD/ABcD/EEEE（美国）在这里略去
                     # RDS 信息字
                     # block_number 的取值为 0、1、2、3，所以可以这样依次填入 8 个字节
                     group[block_number*2] = (dataword >> 8) & 255
                     group[block_number*2+1] = dataword & 255
                     group_good_blocks_counter += 1
                     #print('group_good_blocks_counter:', group_good_blocks_counter)
                 if group_good_blocks_counter == 5:
                     #print(group)
                     bytes_out.append(group) # 列表中的每个元素都包含 8 个字节
             block_bit_counter = 0
             block_number = (block_number + 1) % 4
             blocks_counter += 1
             if blocks_counter == 50:
                 if wrong_blocks_counter > 35: # 这么多块都出错了，肯定是失去同步了
                     print(f"失去同步（共 {blocks_counter} 个块，其中 {wrong_blocks_counter} 个出错）")
                     synced = False
                     presync = False
                 else:
                     print(f"保持同步（共 {blocks_counter} 个块，其中 {wrong_blocks_counter} 个出错）")
                 blocks_counter = 0
                 wrong_blocks_counter = 0

 ###########
 # 解析器  #
 ###########

 # RBDS 标准附录 F 中的表 F.1（北美）和表 F.2（欧洲）
 #              欧洲                  北美
 pty_table = [["未定义",             "未定义"],
              ["新闻",               "新闻"],
              ["时事",               "资讯"],
              ["资讯",               "体育"],
              ["体育",               "谈话节目"],
              ["教育",               "摇滚乐"],
              ["戏剧",               "经典摇滚"],
              ["文化",               "成人流行金曲"],
              ["科学",               "轻摇滚"],
              ["综合节目",           "流行金曲榜（Top 40）"],
              ["流行音乐",           "乡村音乐"],
              ["摇滚乐",             "怀旧金曲"],
              ["轻音乐",             "舒缓音乐"],
              ["轻古典音乐",         "怀旧音乐"],
              ["严肃古典音乐",       "爵士乐"],
              ["其他音乐",           "古典音乐"],
              ["天气",               "节奏布鲁斯"],
              ["财经",               "柔和节奏布鲁斯"],
              ["儿童节目",           "语言节目"],
              ["社会话题",           "宗教音乐"],
              ["宗教",               "宗教谈话节目"],
              ["听众热线",           "主持人节目"],
              ["旅行",               "公共广播"],
              ["休闲",               "校园广播"],
              ["爵士乐",             "西班牙语谈话节目"],
              ["乡村音乐",           "西班牙语音乐"],
              ["本国音乐",           "嘻哈音乐"],
              ["怀旧金曲",           "未分配"],
              ["民间音乐",           "未分配"],
              ["纪录片",             "天气"],
              ["警报测试",           "紧急广播测试"],
              ["警报",               "紧急广播"]]
 pty_locale = 1 # 如果在欧洲，将它设为 0，使用第一列

 # 参见标准第 72 页附录 D 中的表 D.2
 coverage_area_codes = ["本地",
                        "国际",
                        "全国",
                        "跨地区",
                        "区域 1",
                        "区域 2",
                        "区域 3",
                        "区域 4",
                        "区域 5",
                        "区域 6",
                        "区域 7",
                        "区域 8",
                        "区域 9",
                        "区域 10",
                        "区域 11",
                        "区域 12"]

 radiotext_AB_flag = 0
 radiotext = [' ']*65
 first_time = True
 for group in bytes_out:
     group_0 = group[1] | (group[0] << 8)
     group_1 = group[3] | (group[2] << 8)
     group_2 = group[5] | (group[4] << 8)
     group_3 = group[7] | (group[6] << 8)

     group_type = (group_1 >> 12) & 0xf # 各个组类型的含义如下，我们这里只解码 RT，也就是广播文本：["BASIC", "PIN/SL", "RT", "AID", "CT", "TDC", "IH", "RP", "TMC", "EWS", "___", "___", "___", "___", "EON", "___"]
     AB = (group_1 >> 11 ) & 0x1 # 1 表示 B，0 表示 A

     #print("group_type:", group_type) # 相当于消息类型，我在自己录制的信号中只看到了类型 0 和 2
     #print("AB:", AB)

     program_identification = group_0     # "PI"

     program_type = (group_1 >> 5) & 0x1f # "PTY"
     pty = pty_table[program_type][pty_locale]

     pi_area_coverage = (program_identification >> 8) & 0xf
     coverage_area = coverage_area_codes[pi_area_coverage]

     pi_program_reference_number = program_identification & 0xff # 就是一个整数

     if first_time:
         print("节目类型（PTY）", pty)
         print("节目编号", pi_program_reference_number)
         print("覆盖区域", coverage_area)
         first_time = False

     if group_type == 2:
         # 广播文本的 A/B 标志位翻转时，清空当前的广播文本
         if radiotext_AB_flag != ((group_1 >> 4) & 0x01):
             radiotext = [' ']*65
         radiotext_AB_flag = (group_1 >> 4) & 0x01
         text_segment_address_code = group_1 & 0x0f
         if AB:
             radiotext[text_segment_address_code * 2    ] = chr((group_3 >> 8) & 0xff)
             radiotext[text_segment_address_code * 2 + 1] = chr(group_3        & 0xff)
         else:
             radiotext[text_segment_address_code *4     ] = chr((group_2 >> 8) & 0xff)
             radiotext[text_segment_address_code * 4 + 1] = chr(group_2        & 0xff)
             radiotext[text_segment_address_code * 4 + 2] = chr((group_3 >> 8) & 0xff)
             radiotext[text_segment_address_code * 4 + 3] = chr(group_3        & 0xff)
         print(''.join(radiotext))
     else:
         pass
         #print("暂不支持的组类型", group_type)

.. raw:: html

   </details>

再贴一次，已经用上面这段代码测试过的 FM 广播信号可以在 `这里下载 <https://github.com/777arc/498x/blob/master/fm_rds_250k_1Msamples.iq?raw=true>`_ 。

如果你还想听听电台里到底在放些什么，只需要在 “获取信号” 这一小节的代码后面紧接着加上下面这几行，就可以把音频信号解调出来了（特别感谢 `Joel Cordeiro <http://github.com/joeugenio>`_ 提供的代码）：

.. code-block:: python

 # 将下面的代码紧接着放到 “获取信号” 小节的代码之后

 from scipy.io import wavfile

 # 解调
 x = np.diff(np.unwrap(np.angle(x)))

 # 去加重滤波器，H(s) = 1/(RC*s + 1)，通过双线性变换设计成 IIR 滤波器
 bz, az = bilinear(1, [75e-6, 1], fs=sample_rate)
 x = lfilter(bz, az, x)

 # 进行 6 倍抽取，得到单声道音频
 x = x[::6]
 sample_rate_audio = sample_rate/6

 # 将音量归一化到 -1 和 +1 之间
 x /= np.max(np.abs(x))

 # 有些电脑需要 int16 类型的数据
 x *= 32767
 x = x.astype(np.int16)

 # 保存为 WAV 文件，例如可以用 Audacity 打开它
 wavfile.write('fm.wav', int(sample_rate_audio), x)

这里最复杂的部分是去加重滤波器（De-emphasis Filter），感兴趣的话可以看看 `这里的介绍 <https://wiki.gnuradio.org/index.php/FM_Preemphasis>`_ 。当然，如果你不介意听起来高低音不太平衡，这一步其实也可以省略。
你可能会好奇，这个用 `IIR <https://en.wikipedia.org/wiki/Infinite_impulse_response>`_ 实现的去加重滤波器的频率响应长什么样呢？
如下图所示，它并没有把哪个频率的分量完全滤除，所以更像是一个 “整形” 滤波器。

.. image:: images/fm_demph_filter_freq_response_zh.svg
   :align: center
   :target: ../_images/fm_demph_filter_freq_response_zh.svg
   :alt: FM 广播接收机中去加重滤波器的频率响应。

********************************
代码来源与致谢
********************************

本章中接收 RDS 的大部分步骤都改编自 GNU Radio 对 RDS 的实现。你可以在 GNU Radio 的一个叫做 `gr-rds <https://github.com/bastibl/gr-rds>`_ 的树外模块（Out-of-Tree Module）中找到它。
这个模块最初由 Dimitrios Symeonidis 开发，后来由 Bastian Bloessl 维护，在此感谢两位作者所做的工作。
在编写这一章时，我先找了一段能正常解码的 FM 广播信号，用 GNU Radio 中的 gr-rds 跑通了整个流程，然后才慢慢地把里面的模块（包括许多 GNU Radio 自带的模块）一个个改写成 Python 代码。
这个过程还真花了我不少时间。一方面，内置模块中的一些细节很容易被忽略。另一方面，把流式信号处理（即每次调用 :code:`work` 函数处理几千个采样点，并且在两次调用之间保留状态）改写成一段 Python 代码，有时也并没有想象中那么简单。
用 GNU Radio 做这类原型验证实在是太方便了。要是没有它，我还真没办法写出这一整套能正常工作的 Python 代码。

********************************
RDS 的拓展阅读
********************************

#. https://en.wikipedia.org/wiki/Radio_Data_System
#. `https://www.sigidwiki.com/wiki/Radio_Data_System_(RDS) <https://www.sigidwiki.com/wiki/Radio_Data_System_(RDS)>`_
#. https://github.com/bastibl/gr-rds
#. https://www.gnuradio.org/

******************************************
外部资源与 Python 示例代码
******************************************

包含调试用的绘图和打印语句的本章示例代码可以在 `这里 <https://raw.githubusercontent.com/777arc/PySDR/refs/heads/master/figure-generating-scripts/rds_demo.py>`__ 找到。你也可以打开 `本章的 marimo 笔记本 <../../marimo/rds_demo.html>`_ ，直接在浏览器中运行。程序会自动下载 FM 广播信号，你不需要安装任何软件。
