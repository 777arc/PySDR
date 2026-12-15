.. _sync-chapter:

################
同步
################

.. raw:: html
   :file: includes/navigation.html

在本章中，我们将学习如何对接收到的无线信号进行定时同步和频率同步。
具体而言，我们需要校正载波频率偏移（Carrier Frequency Offset，后文简称频偏），确定每个符号的采样时刻以及每一帧的起始位置。
我们将使用 Python 来实现 Mueller and Muller 时钟恢复算法和科斯塔斯环（Costas Loop）。

***************************
接收端的同步
***************************

在前面的章节中，我们已经讨论了如何利用 QPSK 等数字调制方案无线传输数据，以及如何通过脉冲整形来限制信号所占用的带宽。
如果无线信道中的噪声比较大（比如接收端的信噪比很低），我们还可以使用信道编码。当然，在对信号进行数字处理之前，尽可能地滤除我们不感兴趣的那部分信号总归是有好处的。

在本章中，我们将着重讨论接收端是如何进行同步的。
同步其实是接收端在进行解调和信道解码 *之前* 所做的一系列处理。
下图展示了从发射机经由无线信道到接收机的整个过程，其中用黄色标出了本章涉及的几个模块。
（这张图省略了一些细节，比如大部分通信系统中还会有均衡和复用等操作。）

.. image:: images/sync-diagram_zh.svg
   :align: center
   :target: ../_images/sync-diagram_zh.svg
   :alt: 无线通信系统的收发链路，黄色部分是本章将要讨论的定时同步和频率同步等模块。

***************************
模拟无线信道
***************************

在学习如何实现定时同步和频率同步之前，我们得先让仿真出来的信号更接近实际接收到的信号。
如果不给信号加上一个随机的延迟，定时同步就太简单了，我们只需考虑用到的几个滤波器一共使信号延迟了多少个采样点。
此外，我们还需要模拟一下频偏。正如稍后你会看到的，振荡器并不完美，因此发射机和接收机的中心频率之间总会有那么一点偏差。

让我们看看如何用 Python 模拟一个非整数个采样周期的延迟以及一个频偏。
本章将沿用脉冲整形章节中 Python 练习的代码（有需要的话，可以点击下方展开），后续的代码都接在这段代码之后。

.. raw:: html

   <details>
   <summary>脉冲整形章节中的 Python 代码</summary>

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy import signal
    import math

    # 这部分代码来自脉冲整形章节的 Python 练习
    num_symbols = 100
    sps = 8
    bits = np.random.randint(0, 2, num_symbols) # 我们要传输的数据，即一串 1 和 0
    pulse_train = np.array([])
    for bit in bits:
        pulse = np.zeros(sps)
        pulse[0] = bit*2-1 # 把第一个采样点设为 1 或 -1
        pulse_train = np.concatenate((pulse_train, pulse)) # 把这 8 个采样点加到信号的末尾

    # 创建升余弦滤波器
    num_taps = 101
    beta = 0.35
    Ts = sps # 假设采样率为 1 Hz，采样周期就是 1 秒，因而符号周期为 8 秒
    t = np.arange(-51, 52) # 译者注：不包含 52，从 -51 到 51 共 103 个点。这里并没有用到上面的 num_taps
    h = np.sinc(t/Ts) * np.cos(np.pi*beta*t/Ts) / (1 - (2*beta*t/Ts)**2)

    # 对信号进行滤波，完成脉冲整形
    samples = np.convolve(pulse_train, h, "same")

.. raw:: html

   </details>

相信学到这里，你已经能够自己动手画出感兴趣的信号了，因此接下来我们会省略和画图有关的代码。
其实，为了把图画成本书中的样子，往往还需要额外写不少代码，这部分代码并不影响我们对算法的理解。

接下来，我们要模拟信号在无线信道中传播所经历的延迟。
一个很简单的办法就是将数组中的采样点往后移动几个位置，但这样做只能让信号延迟 *整数* 个采样周期。
如果信号在空中传播所经历的延迟恰好是 0.4 个采样周期，我们该把数组往后挪几位呢？这时候就需要用到 “分数延迟滤波器（Fractional Delay Filter）” 了。

分数延迟滤波器
########################

分数延迟滤波器是一种全通滤波器（All-Pass Filter）。理想情况下，它允许所有频率的信号通过，同时给信号引入一定的延迟。
通常，我们只需要考虑 -0.5 到 0.5 个采样周期之间的延迟，因为整数部分可以直接通过改变数组的索引来实现。

我们给整个信号引入了一个固定的时间延迟，这在频域中对应的是一个线性的相移（即相移的大小与频率成正比）。
由于信号中各个频率分量都延迟了相同的时间，信号的形状并没有发生变化，只是晚到了一会儿而已。
注意，这和给所有频率分量都加上一个相同的相移是两回事。仔细想一想，同样是移动半个周期，频率越低的正弦波，所对应的时间延迟就越长，反之亦然。

下面我们使用对 sinc 函数加窗的方法，在 Python 中创建一个分数延迟滤波器：

.. code-block:: python

    # 创建并使用分数延迟滤波器
    delay = 0.4 # 分数延迟，单位为采样点
    N = 21 # 滤波器抽头数，取奇数
    n = np.arange(-(N-1)//2, N//2+1) # -10,-9,...,0,...,9,10
    h = np.sinc(n - delay) # 计算滤波器抽头
    h *= np.hamming(N) # 加窗，使滤波器的脉冲响应在两端逐渐衰减到 0 附近
    h /= np.sum(h) # 归一化，使增益为 1，毕竟我们不希望改变信号的幅度和功率
    samples = np.convolve(samples, h) # 对信号进行滤波

可以看到，我们使用了 :code:`sinc()` 函数来计算滤波器抽头。回忆一下，时域中的 sinc 函数对应频域中的一个矩形，而这里的矩形恰好覆盖了我们感兴趣的整个频率范围。
因此，信号通过这个滤波器后，波形不变，只是在时间上延迟了一点，在这个例子中是 0.4 个采样周期。
别忘了，使用一个有 :math:`N` 个抽头的线性相位 FIR 滤波器对信号进行卷积，本身就会引入 :math:`(N-1)/2` 个采样周期的延迟。

把滤波前后的信号画在一起看看，你就能观察到这 0.4 个采样周期的延迟了。下图中我们特意将信号放大到只能看到几个符号的程度，否则你很难看出它们有什么区别。

.. image:: images/fractional-delay-filter_zh.svg
   :align: center
   :target: ../_images/fractional-delay-filter_zh.svg
   :alt: 将信号延迟 0.4 个采样周期前后的波形对比。

引入频偏
##########################

为了让我们的仿真更加贴近实际，接下来给信号加上一个频偏。
假设我们仿真时使用的采样率为 1 MHz（其实取多少都无所谓，稍后你就会明白为什么随便选一个数会方便一些）。
如果我们想模拟一个 13 kHz 的频偏（同样是随便选的一个数），可以这样做：

.. code-block:: python

    # 引入频偏
    fs = 1e6 # 假设采样率为 1 MHz
    fo = 13000 # 模拟 13 kHz 的频偏
    Ts = 1/fs # 计算采样周期
    t = np.arange(0, Ts*len(samples), Ts) # 生成时间向量
    samples = samples * np.exp(1j*2*np.pi*fo*t) # 对信号进行频移

下图展示了引入频偏前后的信号：

.. image:: images/sync-freq-offset_zh.svg
   :align: center
   :target: ../_images/sync-freq-offset_zh.svg
   :alt: 在 Python 中仿真得到的信号，以及给它加上频偏后的样子。

你可能已经注意到了，到目前为止我们一直都没有画出信号的 Q 分量。因为我们传输的是 BPSK，Q 分量始终为 0。
现在我们为了模拟无线信道对信号进行了频移，信号的能量分布在了 I 和 Q 两个分量上，因此接下来我们需要把两者都画出来。
你可以试试其他的频偏。比如把频偏降到 1 kHz 左右，此时正弦波的一个周期足以横跨许多个符号，在 I 和 Q 分量的包络上就能很清楚地观察到正弦波的形状。

至于为什么采样率可以随便选，仔细观察一下上面的代码就会发现，真正起作用的是 :code:`fo` 和 :code:`fs` 的比值。

你可以把上面这两段代码看作我们的 “无线信道”。它们应该放在发射端的代码（也就是我们在脉冲整形章节中写的代码）之后、接收端的代码之前。
本章接下来的内容就都和接收端有关了。

***************************
定时同步
***************************

我们通过无线方式发射一个信号，信号在空中传播需要一定的时间，因此到达接收机时会有一个随机的相移。
假设我们已经知道了发射机每秒钟发送多少个符号，接收机直接按照这个速率对符号进行采样不就行了吗？
回忆一下 :ref:`pulse-shaping-chapter` 章节中的 Python 练习，即使采样的间隔完全正确，我们也很难碰巧就采在了脉冲的峰值处。
如果你对此还有些疑惑，可以回过头去看看那个练习中对比不同采样时刻的三幅星座图。

大多数定时同步算法都会用到某种形式的锁相环（Phase-Locked Loop，PLL）。我们在这里不会深入讨论锁相环，不过有必要知道这个术语，感兴趣的读者可以自行查阅相关资料。
简单来说，锁相环是一个闭环系统，它通过反馈来不断地调整某个量。具体到我们的例子中，我们想要调整的是采样时刻，以便每次都能采到符号的峰值。

你可以把定时恢复（Timing Recovery）想象成接收机中的一个模块，和滤波器类似，输入是一串采样点，输出也是一串采样点。
我们需要告诉这个模块一些和信号有关的信息，其中最重要的就是每个符号有多少个采样点（如果你并不完全清楚发射端是如何发射的，给个你认为最有可能的值也行）。

有意思的是，这个模块还起到了 “抽取器（Decimator）” 的作用，即输出的采样点数只有输入的几分之一。
我们希望每个数字符号最终只保留一个采样点，因此每个符号原来有几个采样点，抽取倍数就是几。
举个例子，假设发射机每秒钟传输 100 万个符号，而我们以 16 Msps 的采样率接收信号，那么每个符号就会有 16 个采样点。
此时，进入定时同步模块的信号的采样率为 16 Msps，出来时就只剩下 1 Msps 了，恰好每个符号一个采样点。

大多数定时恢复算法都利用了这样一个特性，即我们传输的数字符号所对应的脉冲会先上升再下降，而我们希望采样的位置恰好就在峰值处。
当然，BPSK 的脉冲还可能是朝下的。换句话说，我们想要在脉冲的 *绝对值* 最大的地方采样：

.. image:: images/symbol_sync2_zh.svg
   :scale: 40 %
   :align: center
   :alt: 在脉冲峰值处采样时得到的星座图。

定时恢复的方法有很多，大都采用了类似于锁相环的结构，区别往往在于如何计算并修正定时偏差。
我们用 :math:`\mu` 来表示这个偏差，在代码中对应的变量名为 :code:`mu` ，每循环一次就更新一次它的值。
它的单位是采样点，表示为了在理想的时刻采样，我们需要将采样位置移动多少个采样点。
比如 :code:`mu = 3.61` 就意味着采样位置需要移动 3.61 个采样点。由于每个符号有 8 个采样点，因此每移动 8 个采样点，就又回到了下一个符号中的相同位置。

下面这段 Python 代码实现了 Mueller and Muller（M&M）时钟恢复算法：

.. code-block:: python

    mu = 0 # 采样相位的初始估计值
    out = np.zeros(len(samples) + 10, dtype=np.complex64)
    out_rail = np.zeros(len(samples) + 10, dtype=np.complex64) # 保存判决结果，每次循环都需要用到当前和前两次的值
    i_in = 0 # 输入采样点序号
    i_out = 2 # 输出采样点序号（前两个输出先设为 0）
    while i_out < len(samples) and i_in+16 < len(samples):
        out[i_out] = samples[i_in] # 取出我们认为 “最好” 的那个采样点
        out_rail[i_out] = int(np.real(out[i_out]) > 0) + 1j*int(np.imag(out[i_out]) > 0)
        x = (out_rail[i_out] - out_rail[i_out-2]) * np.conj(out[i_out-1])
        y = (out[i_out] - out[i_out-2]) * np.conj(out_rail[i_out-1])
        mm_val = np.real(y - x)
        mu += sps + 0.3*mm_val
        i_in += int(np.floor(mu)) # 因为要用作数组索引，所以向下取整
        mu = mu - np.floor(mu) # 去掉 mu 的整数部分
        i_out += 1 # 输出采样点序号加 1
    out = out[2:i_out] # 去掉开头的两个 0，以及从 i_out 开始没有填入数据的部分
    samples = out # 如果你想把这段代码和后面的科斯塔斯环连起来用，就加上这一行

让我们看看这段代码是如何工作的。
定时恢复模块的输入是一串 “接收” 到的采样点，每循环一次就输出一个采样点（注意 :code:`i_out` 每次都加 1）。
而输入采样点序号 :code:`i_in` 就没这么简单了。我们每次都会跳过若干个采样点，试图取出下一个 “正确” 的采样点，也就是脉冲峰值处的那个点。

随着越来越多的采样点被送入这个模块，环路通过不断调整 :code:`mu` 来逐渐和符号同步（至少它是在努力这么做）。
注意，我们把 :code:`mu` 的整数部分加到了 :code:`i_in` 上，然后从 :code:`mu` 中去掉了这部分，只留下了小数部分。别忘了，每次循环计算出来的 :code:`mm_val` 可正可负。
一旦完全同步，接收机就应该每次都能取到符号/脉冲正中间的那个采样点了。
你可以试着调整一下代码中的 0.3，这个数值越大，反馈环路的反应就越快，当然，也就越容易出现稳定性问题。

下图是一个运行结果。为了方便观察，这里我们暂时 *去掉* 了之前加入的分数延迟和频偏。
由于没有了频偏，Q 分量又全都变成了 0，所以我们只画出了 I 分量。为了方便你上下对照每个比特，我们把三幅图竖着排在了一起。

**上图**
    原始的 BPSK 符号，即 1 和 -1。回忆一下，因为每个符号有 8 个采样点，所以我们在相邻的两个符号之间填充了 7 个 0。
**中图**
    经过脉冲整形，尚未送入符号同步模块的采样点。
**下图**
    符号同步模块的输出，每个符号只有 1 个采样点。我们可以直接把它送给解调器，对于 BPSK 而言，解调无非就是看看这个值大于 0 还是小于 0。

.. image:: ../_images/time-sync-output.svg
   :align: center
   :target: ../_images/time-sync-output.svg
   :alt: 从上到下依次为发送的符号、脉冲整形后的信号和符号同步模块的输出。

让我们重点关注最下面那幅图。可以看到，符号同步模块花了将近 30 个符号的时间才找到正确的延迟，也就是我们所说的 “锁定（Lock）”。
由于同步需要一定的时间，许多通信协议都会在数据包的开头加上一段包含同步序列的前导码（Preamble）。
它一方面告诉接收机有一个新的数据包到了，另一方面也给接收机留出了同步的时间。

再看看 30 个采样点之后的部分，我们又得到了一个个 1 和 -1，而且和最上面那幅图中的原始数据一一对应！
当然，这也得益于我们在仿真中没有加入任何噪声。你可以试着加上一些噪声或延迟，看看此时同步的效果如何。
如果我们使用的是 QPSK，处理的就会是复数了，不过方法是一样的。

****************************************
在定时同步中引入插值
****************************************

你可能会问，万一脉冲的峰值恰好落在两个采样点之间呢？
事实上，无线信道所引入的随机延迟很难恰好是采样周期的整数倍，尤其是当我们每个符号只接收到 2 个或 4 个采样点时，想要碰巧采到峰值就更难了。
因此，符号同步模块通常会先对输入的采样点进行一定倍数的插值（Interpolation），比如 16 倍。
这样一来，我们就可以移动 *不足一个* 采样周期的距离，在两个实际采样点 “之间” 采样，从而尽可能地采在每个符号的峰值处。
注意，插值针对的是输入的采样点，符号同步模块的输出仍然是每个符号 1 个采样点。

回到上面的 Python 代码，我们在进行定时同步时并没有做任何插值。
现在，把本章开头模拟分数延迟的那段代码加回来，让接收信号的延迟更贴近实际情况，频偏暂时先不加。
重新运行一下仿真，你会发现这次怎么也没法完全同步了。原因就在于，无论 :code:`mu` 算得多么精确，我们都只能从现有的采样点中挑一个，没法在两个采样点之间再采一个点来补偿这部分延迟。
让我们把插值加进来试试。

在 Python 中，一个很方便的做法是使用 SciPy 的 :code:`signal.resample` 或 :code:`signal.resample_poly` 函数。两者实现的功能相同，但内部的实现方式不同。这里我们使用后者，因为它通常会快一些。
假设我们进行 16 倍插值（16 是随便选的，你也可以试试其他值），即每两个相邻的采样点之间额外插入 15 个采样点。
这件事只需要一行代码就能搞定，记得把它放在定时同步 *之前* （也就是上面那一大段代码之前）。顺便把插值前后的信号都画出来，看看有什么区别：

.. code-block:: python

 samples_interpolated = signal.resample_poly(samples, 16, 1)

 # 画出插值前后的信号
 plt.figure('插值前')
 plt.plot(samples,'.-')
 plt.figure('插值后')
 plt.plot(samples_interpolated,'.-')
 plt.show()

把图放大，再放大，你会发现信号还是原来那个信号，只不过采样点的数量变成了原来的 16 倍：

.. image:: images/time-sync-interpolated-samples_zh.svg
   :align: center
   :target: ../_images/time-sync-interpolated-samples_zh.svg
   :alt: 使用 Python 对信号进行插值，比较插值前后的采样点。

看到这里，你应该明白我们为什么要在定时同步模块中进行插值了。利用这些额外的采样点，我们就可以补偿不足一个采样周期的那部分延迟。
除了计算 :code:`samples_interpolated` 之外，之前的定时同步代码还得改一行。将 :code:`while` 循环中的第一行替换为：

.. code-block:: python

 out[i_out] = samples_interpolated[i_in*16 + int(mu*16)]

这行代码中有两个地方需要注意。

首先，原来的 :code:`i_in` 已经不能直接拿来当作输入数组的索引了。我们对输入信号进行了 16 倍插值，因此原来索引为 :code:`i_in` 的那个采样点，现在跑到 :code:`i_in*16` 的位置去了。

其次，回忆一下我们在反馈环路中是如何更新 :code:`mu` 的。
每次更新完 :code:`mu` ，我们都把它的整数部分加到了 :code:`i_in` 上。那剩下的小数部分呢？它恰好对应之前我们没办法补偿的、不到一个采样周期的那部分延迟。
现在，原来的一个采样周期被我们分成了 16 份，所以我们只需把这个介于 0 和 1 之间的小数乘以 16，就知道在插值后的信号中还要往后移动几个采样点了。
最后，别忘了方括号里放的是数组索引，必须是整数，因此还需要用 :code:`int()` 取整。

如果上面这段话把你绕晕了，建议你回到最开始那段 Mueller and Muller 时钟恢复的代码，结合每行代码旁边的注释再看一遍。

这次画出来的结果应该和最开始差不多。其实我们只是为了让仿真更接近实际，先在无线信道中引入了一个分数延迟，然后又在接收机的符号同步模块中加了一个插值器来补偿它。

你可以试试其他的插值倍数，也就是把和插值有关的几个 16 换成其他数值。你还可以把频偏加回来，或者在信号到达接收机之前加上一些高斯白噪声，看看它们对同步效果的影响（提示：你可能需要调整一下之前那个 0.3）。

如果我们只加入 1 kHz 的频偏，定时同步的效果如下图所示。这次由于有了频偏，I 和 Q 分量就都得画出来了：

.. image:: ../_images/time-sync-output2.svg
   :align: center
   :target: ../_images/time-sync-output2.svg
   :alt: 在 Python 中给仿真信号加上少量频偏后，定时同步的结果。

虽然看起来可能不太明显，但定时同步依然工作得很好，大约经过 20 到 30 个符号就锁定了。
至于图中为什么会出现正弦波的形状，那是因为我们还没有消除频偏，下一节就来解决这个问题。

接下来我们换个角度，看看定时同步前后的 IQ 图（即星座图）。
回忆一下，在 Python 中，使用散点图就可以把一串采样点画在 IQ 图上了：:code:`plt.plot(np.real(samples), np.imag(samples), '.')` 。
下图中特意去掉了最开始的 30 个符号，因为那时候还没有完成定时同步。由于频偏的存在，剩下的符号几乎都落在了单位圆上。

.. image:: images/time-sync-constellation_zh.svg
   :align: center
   :target: ../_images/time-sync-constellation_zh.svg
   :alt: 定时同步前后信号的 IQ 图。

为了看清楚这些符号到底发生了什么变化，让我们看看星座图随时间变化的动画。
在刚开始的一小段时间里，有些点既不在原点，也不在单位圆上，这正是定时同步模块在寻找正确延迟的过程。这个过程很快，仔细看！
至于为什么会转起来，原因就是频偏。回忆一下，频率反映的是相位随时间的变化率，因此一个固定的频偏就会使 BPSK 的两个星座点不停地旋转（如果把它们经过的位置都保留下来，就得到了上图中的那个圆）。

.. image:: ../_images/time-sync-constellation-animated.gif
   :align: center
   :target: ../_images/time-sync-constellation-animated.gif
   :alt: 带有频偏的 BPSK 信号的 IQ 图，可以看到两簇星座点在不停地旋转。

看到这里，相信你对定时同步做了些什么，以及它是如何工作的，已经有了一个直观的认识。
在实际应用中，我们刚刚写的 :code:`while` 循环每次可能只处理一小段数据（比如 1000 个采样点）。
因此，两次调用同步函数之间，你需要记住上一次的 :code:`mu` 值，以及 :code:`out` 和 :code:`out_rail` 中的最后两个值。

接下来让我们看看频率同步。我们把它分为频率粗同步和频率细同步两步，其中粗同步通常在定时同步之前进行，而细同步则在定时同步之后进行。

**********************************
频率粗同步
**********************************

即使我们将发射机和接收机调谐到相同的中心频率，两者之间也往往会有一个很小的频偏。
这个频偏可能来自硬件本身（比如振荡器不够精确），也可能是收发双方相对运动所产生的多普勒频移（Doppler Shift）。
相对于载波频率而言，这点频偏可能微不足道，但已经足以让我们的数字信号无法被正确解调了。
更麻烦的是，频偏还可能随时间变化，因此我们需要一个一直运行着的反馈环路来跟踪并消除它。

举个例子，Pluto 内部振荡器的最大频率偏差为 25 PPM，也就是中心频率的百万分之二十五。如果你将它调谐到 2.4 GHz，算一下就会发现，最大频偏可以达到 ±60 kHz！
由于 SDR 提供给我们的是基带信号，因此载波上的频偏也会体现在基带信号中。
下图是一个带有少量载波频偏的 BPSK 信号在时域中的样子。想要从这样的波形中直接读出 1 和 0，显然不太容易。我们得在解调之前先把频偏消除掉。

.. image:: images/carrier-offset_zh.svg
   :scale: 60 %
   :align: center
   :alt: 带有少量载波频偏的 BPSK 信号的时域波形。

频率同步通常分为粗同步（Coarse Frequency Synchronization）和细同步（Fine Frequency Synchronization）。
粗同步负责消除 kHz 量级乃至更大的频偏，剩下的那一点就交给细同步去处理。粗同步在定时同步之前进行，细同步在定时同步之后进行。

假设我们发送的基带信号为 :math:`s(t)` ，载波频偏为 :math:`f_o` Hz，那么从数学上来说，接收信号可以表示为：

.. math::

 r(t) = s(t) e^{j2\pi f_o t} + n(t)

其中 :math:`n(t)` 为噪声。

只要能估计出频偏，我们就可以对信号做一次相反方向的频移来消除它。
我们要学习的第一个技巧是对接收信号求平方。为了让后面的数学推导简单一些，我们暂时忽略噪声：

.. math::

 r^2(t) = s^2(t) e^{j4\pi f_o t}

先来看看对 :math:`s(t)` 求平方会发生什么。
对复数求平方是一件很有意思的事情，尤其是当我们在星座图上观察 BPSK 和 QPSK 信号的时候。
下面的动画展示了对 QPSK 信号求一次平方，然后再求一次平方的过程。
我在这里特意选用了 QPSK，因为你会发现，对 QPSK 求一次平方，得到的基本上就是 BPSK，而再求一次平方之后，所有的点就聚成了一簇。
（感谢 http://ventrella.com/ComplexSquaring/ 的作者制作了这么有意思的小工具。）

.. image:: ../_images/squaring-qpsk.gif
   :scale: 80 %
   :align: center
   :alt: 对 QPSK 信号连续求两次平方，星座点由四簇变为两簇，最后合并为一簇。

让我们把 QPSK 的星座图稍微旋转一点，再对幅度进行一定的缩放，使它更接近实际接收到的信号，看看这次会发生什么：

.. image:: ../_images/squaring-qpsk2.gif
   :scale: 80 %
   :align: center
   :alt: 将 QPSK 星座图旋转、缩放后再连续求两次平方，星座点仍然聚成一簇。

还是只有一簇，只不过多了一个相移而已。
也就是说，对 QPSK 连续求两次平方，就能把原来的四簇点合并成一簇，而对于 BPSK，只需求一次平方就够了。

把这些点都合到一起有什么用呢？仔细想一想，我们其实把调制给 “去掉” 了！
原本用来区分不同符号的那些点现在全挤在了一起，相当于我们从头到尾都在发送同一个数。这样一来，剩下的就只有频偏所引入的那个正弦波了（当然还有噪声，我们暂时继续忽略它）。
对于这里讨论的相移键控信号，我们需要对信号取 :math:`N` 次方，其中 :math:`N` 为调制的阶数。这也就意味着，要想用这个技巧，你得事先知道对方使用了什么调制方案。
因此，上面的式子更一般的形式为：

.. math::

 r^N(t) = s^N(t) e^{j2N\pi f_o t}

回到我们的 BPSK 信号，它的调制阶数为 2，因此我们进行频率粗同步时用到的还是一开始那个式子：

.. math::

 r^2(t) = s^2(t) e^{j4\pi f_o t}

我们已经知道了式子中 :math:`s(t)` 这一项发生了什么变化，那么正弦波（即复指数）这一项呢？
可以看到，指数上多乘了一个 :math:`N` ，也就是说，原来频率为 :math:`f_o` 的正弦波，现在频率变成了 :math:`Nf_o` 。
这样一来，估计 :math:`f_o` 就很简单了。我们只需要对信号取 :math:`N` 次方，做一次 FFT，看看峰值出现在哪个频率上就行了。

让我们在 Python 中试试看。重新生成之前的 BPSK 信号，这次先不加分数延迟，直接把信号乘以 :math:`e^{j2\pi f_o t}` 来引入频偏。
这和我们在 :ref:`filters-chapter` 章节中将低通滤波器转换为带通滤波器时用到的频移操作是一样的。

使用本章开头的代码，给信号加上 +13 kHz 的频偏。
如果你也想模拟分数延迟，先加频偏还是先加分数延迟都可以。不过，这两步都要放在脉冲整形 *之后* ，接收端的任何处理（比如定时同步）之前。

现在我们有了一个带有 13 kHz 频偏的信号，分别对它求平方前后的信号做 FFT，看看有什么区别。
学到这里，相信你已经很熟悉如何做 FFT 了，包括其中的 :code:`abs()` 和 :code:`fftshift()` 操作。对于这个练习而言，取完绝对值之后是否再求平方、是否取对数都无所谓。

先看看求平方之前的信号（就是我们平时做的 FFT）：

.. code-block:: python

    psd = np.fft.fftshift(np.abs(np.fft.fft(samples)))
    f = np.linspace(-fs/2.0, fs/2.0, len(psd))
    plt.plot(f, psd)
    plt.show()

.. image:: ../_images/coarse-freq-sync-before.svg
   :align: center
   :target: ../_images/coarse-freq-sync-before.svg
   :alt: 直接对 BPSK 信号做 FFT，频谱中看不到明显的尖峰。

可以看到，频谱中并没有出现一个明显的峰值来告诉我们载波频偏是多少，因为它被信号本身淹没了。

这次我们先对信号求平方（因为是 BPSK，所以只需取 2 次方）：

.. code-block:: python

    # 把这一行加在做 FFT 的那行代码之前
    samples = samples**2

把图放大一些，看看这个尖峰究竟落在哪个频率上：

.. image:: images/coarse-freq-sync_zh.svg
   :align: center
   :target: ../_images/coarse-freq-sync_zh.svg
   :alt: 将 BPSK 信号平方后再做 FFT，在两倍频偏处可以看到一个尖峰。

为了有足够多的采样点来做 FFT，你可以试着增加仿真时的符号数，比如改成 1000 个符号。参与 FFT 运算的采样点越多，我们对频偏的估计就越准确。
再提醒一下，这几行代码要放在定时同步模块 *之前* 。

回忆一下，尖峰所在的频率是 :math:`Nf_o` 。在这个例子中，尖峰出现在 26 kHz 附近，而对于 BPSK，:math:`N=2` 。将这个频率除以 2，得到的结果和我们在本章开头人为加上去的 13 kHz 非常接近！
当然，如果你之前把 13 kHz 换成了别的数也没关系，记得自己当时填的是什么就行了。

那么，用这个方法能测出多大的频偏呢？我们的采样率为 1 MHz，因此我们能看到的频率范围是 -500 kHz 到 500 kHz。
对信号取 :math:`N` 次方的同时，也把频偏放大了 :math:`N` 倍，所以我们能 “看到” 的最大频偏只有 :math:`500/N` kHz。
对于 BPSK 而言，能估计的频偏范围为 ±250 kHz。换成 QPSK 就只剩下 ±125 kHz 了，再大的频偏用这个方法就没法正确估计了。

为了让你对多普勒频移的大小有个直观的认识，假设我们使用 2.4 GHz 频段进行通信，发射机或者接收机以每小时 60 英里的速度向对方靠近（起作用的是两者的相对速度），由此产生的频移大约只有 214 Hz。
在这个例子中，频偏的主要来源很可能还是那个不怎么精确的振荡器。

校正频偏和我们当初模拟频偏的做法几乎一样，都是将信号乘以一个复指数。只不过这次我们希望消除频偏，因此指数上多了一个负号。

注意，下面代码中的 :code:`samples` 是求平方 *之前* 的接收信号。前面求平方只是为了估计频偏。
如果你打算把这几段代码连起来运行，可以像后面的完整示例那样，将平方后的信号另存为 :code:`samples_sq` ，用它来计算频谱。

.. code-block:: python

    max_freq = f[np.argmax(psd)]
    Ts = 1/fs # 计算采样周期
    t = np.arange(0, Ts*len(samples), Ts) # 生成时间向量
    samples = samples * np.exp(-1j*2*np.pi*max_freq*t/2.0)

接下来我们就要学习频率细同步了。你可以先用上面的方法把频偏校正一下，也可以干脆把本章开头设置的频偏改小一些（比如 500 Hz），直接试试细同步的效果。

**********************************
频率细同步
**********************************

刚才通过求平方、做 FFT 来估计频偏的方法更适合做粗同步，整个过程并没有用到反馈。
而对于细同步，我们希望将采样点源源不断地送入一个反馈环路。即使频偏随时间变化，我们也能一直跟踪它，使校正后的频偏尽可能地保持在 0 附近。这里我们又要用到锁相环了。
通常，信号已经在符号级别上完成定时同步时，频率细同步的效果最好。因此，这一节的代码要放在定时同步 *之后* 。

我们将使用一种叫做科斯塔斯环（Costas Loop）的锁相环，它专门用于校正 BPSK、QPSK 等数字信号的载波频偏。
科斯塔斯环由通用电气公司的 John P. Costas 于 20 世纪 50 年代发明，对现代数字通信产生了深远的影响。

有意思的是，科斯塔斯环在消除频偏的同时，还能顺带把相位偏差也消除掉。对于 BPSK 而言，校正之后信号的能量就都集中在 I 轴上了。
回忆一下，频率和相位的变化率直接相关，因此我们可以把两者放在一起跟踪。
下图展示了科斯塔斯环的工作原理（为了方便，公式中省略了几个不影响其功能的 1/2）：

.. image:: images/costas-loop_zh.svg
   :align: center
   :target: ../_images/costas-loop_zh.svg
   :alt: 科斯塔斯环的框图及对应的数学表达式。科斯塔斯环是射频信号处理中用到的一种锁相环。

图中的压控振荡器（Voltage Controlled Oscillator，VCO）其实就是一个正弦波/余弦波发生器，产生的信号频率由输入电压决定。
由于我们是在 Python 中进行仿真，因此只需要用一个变量来表示电压的大小，就可以控制所产生的正弦波和余弦波的频率和相位。
科斯塔斯环将接收到的信号与内部生成的复正弦波相乘，试图抵消接收信号中的频偏和相位偏差。
这一过程和 SDR 进行下变频、得到 I 和 Q 两路信号的过程非常相似。

下面我们来看看如何用 Python 实现一个科斯塔斯环：

.. code-block:: python

    N = len(samples)
    phase = 0
    freq = 0
    # 调整下面这两个参数可以改变反馈环路的反应速度（也会影响稳定性）
    alpha = 0.132
    beta = 0.00932
    out = np.zeros(N, dtype=np.complex64)
    freq_log = []
    for i in range(N):
        out[i] = samples[i] * np.exp(-1j*phase) # 根据估计出的相位偏差，反向旋转输入的采样点
        error = np.real(out[i]) * np.imag(out[i]) # 二阶科斯塔斯环的误差计算公式（比如用于 BPSK）

        # 根据误差更新对频偏和相位偏差的估计
        freq += (beta * error)
        freq_log.append(freq * fs / (2*np.pi)) # 将角频率换算为 Hz，记录下来以便后面画图
        phase += freq + (alpha * error)

        # 可选，回忆一下相位每隔 2π 就会重复一次，因此可以将它限制在 0 到 2π 之间
        while phase >= 2*np.pi:
            phase -= 2*np.pi
        while phase < 0:
            phase += 2*np.pi

    # 画出估计的频偏随时间的变化，看看需要多久才能找到正确的频偏
    plt.plot(freq_log,'.-')
    plt.show()

这段代码中有些地方一看就明白，还有些地方可能不是那么直观。让我们一步步来分析。

:code:`samples` 和 :code:`out` 分别存放输入和输出的采样点。
:code:`phase` 和 :code:`freq` 有点类似于之前定时同步代码中的 :code:`mu` ，它们分别保存了当前估计出的相位偏差和频偏。
每循环一次，我们就把一个输入采样点乘以 :code:`np.exp(-1j*phase)` ，得到一个输出采样点。

关键在于如何计算 :code:`error` 这个变量。对于 BPSK 使用的二阶科斯塔斯环而言，计算误差的公式非常简单，将输出采样点的实部（I）和虚部（Q）相乘即可。
想想看，理想情况下 BPSK 信号的 Q 分量应该为 0。只要没有频偏或相位偏差把 I 分量上的能量转移到 Q 分量上，两者的乘积自然也就为 0 了。

如果我们接收的是 QPSK 信号呢？哪怕频率和相位都完全正确，I 和 Q 分量上也都有能量。
这时候就需要用到四阶科斯塔斯环了。它的误差计算也不复杂，只不过多写了几行代码。感兴趣的话可以点击下面展开，我们暂时不会在代码中用到它。
之所以能这样计算，是因为对于 QPSK 而言，理想情况下 I 和 Q 的绝对值应该相等（比如星座点位于 :math:`\pm 1 \pm j` 时，两者的绝对值都为 1）。因此，当频率和相位都对齐时，这两个绝对值的差应该非常接近 0。

.. raw:: html

   <details>
   <summary>四阶科斯塔斯环的误差计算（供感兴趣的读者参考）</summary>

.. code-block:: python

    # 用于 QPSK
    def phase_detector_4(sample):
        if sample.real > 0:
            a = 1.0
        else:
            a = -1.0
        if sample.imag > 0:
            b = 1.0
        else:
            b = -1.0
        return a * sample.imag - b * sample.real

.. raw:: html

   </details>

:code:`alpha` 和 :code:`beta` 分别决定了相位和频率更新的快慢。我选取这两个数值是有一定理论依据的，不过这里就不展开讨论了。
如果你好奇的话，可以自己动手改一改其中一个或者两个参数，看看会发生什么。

我们在每次循环时都把 :code:`freq` 的值记录了下来，这样就可以在最后把它画出来，看看科斯塔斯环是如何一步步找到正确的频偏的。
这里的 :code:`freq` 表示每个采样点相位变化了多少弧度。因此，要想得到以 Hz 为单位的频偏，我们需要将它乘以采样率，再除以 :math:`2\pi` 。
请注意，如果你在科斯塔斯环之前做了定时同步，还得再除以 :code:`sps` （比如 8），因为定时同步模块输出的采样率只有原来的 :code:`1/sps` 。

最后，每次重新计算相位后，我们会根据需要加上或减去若干个 :math:`2\pi` ，使相位始终落在 0 到 :math:`2\pi` 之间。毕竟，相位转了一整圈就又回到原来的位置了。

下面是信号经过科斯塔斯环之前和之后的样子：

.. image:: images/costas-loop-output_zh.svg
   :align: center
   :target: ../_images/costas-loop-output_zh.svg
   :alt: 使用 Python 仿真得到的 BPSK 信号通过科斯塔斯环前后的波形。

再来看看估计出来的频偏是如何随时间逐渐接近实际频偏的（这个例子中的频偏为 -300 Hz）：

.. image:: images/costas-loop-freq-tracking_zh.svg
   :align: center
   :target: ../_images/costas-loop-freq-tracking_zh.svg
   :alt: 科斯塔斯环估计出的频偏逐渐接近实际的频偏，即 -300 Hz。

可以看到，科斯塔斯环花了将近 70 个采样点才完全锁定。在我的这次仿真中，经过频率粗同步之后还剩下大约 -300 Hz 的频偏。你的结果可能和我的不一样。
正如前面提到的，你也可以直接跳过粗同步，自己设置一个初始频偏，看看科斯塔斯环能不能把它找出来。

再回过头去看看前面那张波形图，科斯塔斯环除了消除频偏之外，还把 BPSK 的星座点转回到了 I 轴上，Q 分量又变成了 0。
这就方便了，科斯塔斯环顺带帮我们把 BPSK 的解调工作也做得差不多了，剩下的事情就是判断 I 分量大于 0 还是小于 0。

不过还有一个小问题。I 大于 0 代表发送的是 1，还是 0 呢？
接收到的信号有可能恰好反了过来，无论是科斯塔斯环还是前面的定时同步模块，都没法区分这两种情况。
这时候，之前讨论过的差分编码（Differential Coding）就派上用场了。只要根据前后两个符号有没有发生变化来判断发送的是 1 还是 0，我们也就不在乎当前这个符号到底是 +1 还是 -1 了。
加入差分编码之后，我们使用的调制方案仍然是 BPSK，只不过在发射端调制之前多了一步差分编码，在接收端解调之后多了一步差分解码。

下面的动画展示了定时同步和频率同步一起工作的过程。仔细观察你会发现，定时同步几乎一下子就完成了，而频率同步直到动画快结束的时候才完全稳定下来。
这是因为我把 :code:`alpha` 和 :code:`beta` 设置得太小了，分别只有 0.005 和 0.001。生成这个动画的代码可以在 `这里 <https://github.com/777arc/PySDR/blob/master/figure-generating-scripts/costas_loop_animation.py>`_ 找到。

.. image:: images/costas_animation_zh.gif
   :align: center
   :target: ../_images/costas_animation_zh.gif
   :alt: BPSK 信号完成定时同步后，科斯塔斯环逐渐将旋转的星座点锁定在 I 轴上。

点击下方可以展开本章到目前为止的完整 Python 示例。这段代码已经在 Python 3.12.3 和 NumPy 1.26.4 下测试通过。
在代码的最后，我们还比较了收发两端的比特，统计总共传错了几个。为了看看单靠同步能让 BPSK 的两簇星座点聚得有多紧，这里没有加入加性高斯白噪声（AWGN）。你也可以自己加上去试试，比如在引入分数延迟之后。
注意，代码中画出的 I、Q 分量随时间变化的曲线，取自定时同步之后、频率细同步之前。你可以观察到，BPSK 信号的能量在 I 和 Q 分量之间慢慢地来回转移。
如果你想自己运行一下这段代码，可以直接在浏览器中 `打开这个 marimo 笔记本 <../../marimo/sync_chapter_only_full_example.html>`_ ，无需安装任何软件。

.. raw:: html

   <details>
   <summary>完整的 Python 示例</summary>

.. code-block:: python

   import numpy as np
   import matplotlib.pyplot as plt
   from scipy import signal

   # 生成 BPSK 信号
   num_symbols = 100
   sps = 8
   bits = np.random.randint(0, 2, num_symbols) # 我们要传输的数据，即一串 1 和 0
   pulse_train = np.array([])
   for bit in bits:
      pulse = np.zeros(sps)
      pulse[0] = bit*2-1 # 把第一个采样点设为 1 或 -1
      pulse_train = np.concatenate((pulse_train, pulse)) # 把这 8 个采样点加到信号的末尾

   # 对 BPSK 信号进行脉冲整形
   num_taps = 101
   beta = 0.35
   Ts = sps # 假设采样率为 1 Hz，采样周期就是 1 秒，因而符号周期为 8 秒
   t = np.arange(-51, 52) # 不包含 52，因此这里一共有 103 个采样点
   h = np.sinc(t/Ts) * np.cos(np.pi*beta*t/Ts) / (1 - (2*beta*t/Ts)**2)
   samples = np.convolve(pulse_train, h, 'same')

   # 创建并使用分数延迟滤波器，模拟随机的定时偏差
   delay = 0.456 # 分数延迟，单位为采样点
   N = 21 # 滤波器抽头数，取奇数
   n = np.arange(-(N-1)//2, N//2+1) # -10,-9,...,0,...,9,10
   h = np.sinc(n - delay) # 计算滤波器抽头
   h *= np.hamming(N) # 加窗，使滤波器的脉冲响应在两端逐渐衰减到 0 附近
   h /= np.sum(h) # 归一化，使增益为 1，毕竟我们不希望改变信号的幅度和功率
   samples = np.convolve(samples, h) # 对信号进行滤波

   # 这次我们加上一个比较大的频偏
   fs = 1e6 # 假设采样率为 1 MHz
   fo = 13000 # 模拟 13 kHz 的频偏，注意，这是粗同步要处理的频偏！
   Ts = 1/fs # 计算采样周期
   t = np.arange(0, Ts*len(samples), Ts) # 生成时间向量
   samples = samples * np.exp(1j*2*np.pi*fo*t) # 对信号进行频移

   # 频率粗同步，估计并校正频偏
   samples_sq = samples**2
   psd = np.fft.fftshift(np.abs(np.fft.fft(samples_sq, 2048)))
   f = np.linspace(-fs/2.0, fs/2.0, len(psd))
   max_freq = f[np.argmax(psd)] / 2.0
   print(f"估计出的频偏为 {max_freq:.2f} Hz")
   Ts = 1/fs # 计算采样周期
   t = np.arange(0, Ts*len(samples), Ts) # 生成时间向量
   samples = samples * np.exp(-1j*2*np.pi*max_freq*t)

   # 此时剩下的频偏应该已经小于 1 kHz 了，具体取决于上面做 FFT 时用的点数

   # 符号同步（定时同步）
   mu = 0 # 采样相位的初始估计值
   out = np.zeros(len(samples) // sps + 2, dtype=np.complex64)
   out_rail = np.zeros(len(samples) // sps + 2, dtype=np.complex64) # 保存判决结果，每次循环都需要用到当前和前两次的值
   i_in = 0 # 输入采样点序号
   i_out = 2 # 输出采样点序号（前两个输出先设为 0）
   interpolation_factor = 16
   samples_interpolated = signal.resample_poly(samples, interpolation_factor, 1)
   while i_out < len(samples) and i_in+16 < len(samples):
      out[i_out] = samples_interpolated[i_in*interpolation_factor + int(mu*interpolation_factor)]
      out_rail[i_out] = int(np.real(out[i_out]) > 0) + 1j*int(np.imag(out[i_out]) > 0)
      x = (out_rail[i_out] - out_rail[i_out-2]) * np.conj(out[i_out-1])
      y = (out[i_out] - out[i_out-2]) * np.conj(out_rail[i_out-1])
      mm_val = np.real(y - x)
      mu += sps + 0.3*mm_val
      i_in += int(np.floor(mu)) # 因为要用作数组索引，所以向下取整
      mu = mu - np.floor(mu) # 去掉 mu 的整数部分
      i_out += 1 # 输出采样点序号加 1
   out = out[3:i_out] # 去掉开头受滤波器瞬态影响的几个采样点，以及从 i_out 开始没有填入数据的部分
   samples = out

   plt.figure(2)
   plt.plot(np.real(samples))
   plt.plot(np.imag(samples))
   plt.xlabel('采样点序号')
   plt.ylabel('采样值')
   plt.legend(['I', 'Q'])
   plt.grid()

   N = len(samples)
   phase = 0
   freq = 0
   # 调整下面这两个参数可以改变反馈环路的反应速度（也会影响稳定性）
   alpha = 0.132
   beta = 0.00932
   out = np.zeros(N, dtype=np.complex64)
   freq_log = []
   for i in range(N):
      out[i] = samples[i] * np.exp(-1j*phase) # 根据估计出的相位偏差，反向旋转输入的采样点
      error = np.real(out[i]) * np.imag(out[i]) # 二阶科斯塔斯环的误差计算公式（比如用于 BPSK）

      # 根据误差更新对频偏和相位偏差的估计
      freq += (beta * error)
      freq_log.append(freq * fs / (2*np.pi)) # 译者注：已经做过符号同步，换算为 Hz 时这里的 fs 应改为 fs/sps
      phase += freq + (alpha * error)

      # 可选，回忆一下相位每隔 2π 就会重复一次，因此可以将它限制在 0 到 2π 之间
      while phase >= 2*np.pi:
         phase -= 2*np.pi
      while phase < 0:
         phase += 2*np.pi

   # 计算误码率（BER）
   rx_bits = (np.real(out) > 0).astype(int)
   num_bit_errors = np.sum(rx_bits != bits[:len(rx_bits)])
   print(f"共接收 {len(rx_bits)} 比特，其中有 {num_bit_errors} 比特出错，误码率为 {num_bit_errors/len(rx_bits):.4f}")

   # 画出估计的频偏随时间的变化，看看需要多久才能找到正确的频偏
   plt.figure(0)
   plt.plot(freq_log,'.-')
   plt.xlabel('采样点序号')
   plt.ylabel('频偏估计值 [Hz]')

   # 看起来大约 80 个采样点之后就同步了，让我们用剩下的 20 个采样点画出星座图
   plt.figure(1)
   plt.plot(np.real(out[80:]), np.imag(out[80:]), '.')
   plt.xlabel('I')
   plt.ylabel('Q')
   plt.xlim(-1.5, 1.5)
   plt.ylim(-1.5, 1.5)
   plt.grid()
   plt.show()

.. raw:: html

   </details>

到这里，定时同步、频率粗同步和频率细同步我们都已经亲手实现过一遍了。接下来看看，使用 GNU Radio 自带的模块如何完成这些工作。

下面这个交互式的 GNU Radio 流图让 BPSK 信号通过一个可以调整噪声大小、频偏和定时偏差的信道，然后 `先使用 Polyphase Clock Sync 模块进行定时同步，再使用科斯塔斯环进行频率和相位同步 <https://gnuradioworld.com/examples/digital/synchronization-bpsk-recovery/>`_ 。
三幅星座图分别对应刚接收到的信号、完成时钟恢复后的信号和完全同步后的信号。
你可以先把几个参数都调小一些，看看顺利锁定时星座图是什么样的。然后慢慢调大频偏，看看调到多大的时候科斯塔斯环就跟不上了，星座点又开始转起圈来。

.. raw:: html

   <!-- ════════ GNU RADIO WORLD EMBED ════════ -->
   <iframe
             src="https://gnuradioworld.com/?embed=1&zoom=60%#example=digital/synchronization_bpsk_recovery"
             title="PySDR：BPSK 信号的定时同步和频率同步"
             loading="lazy"
             allow="cross-origin-isolated; fullscreen"
             style="display:block; width:100%; aspect-ratio:21/9; min-height:345px; border:0; margin:18px auto 26px;"
           ></iframe>
   <!-- ════════ /GNU RADIO WORLD EMBED ════════ -->

***************************
帧同步
***************************

现在我们已经知道如何消除接收信号中的定时偏差、频偏和相位偏差了。
不过，大多数现代通信协议并不会以 100% 的占空比，一刻不停地传输比特。我们通常是一个数据包接着一个数据包，或者说一帧接着一帧地传输数据的。
那么，接收机怎么知道新的一帧从哪里开始呢？

通常，MAC 层的帧头会告诉我们这一帧有多少个字节，由此我们可以算出它包含多少个符号或者采样点。
不过，要想读出帧头，首先得找到这一帧的起始位置。

下图展示了一个 Wi-Fi 帧的结构。注意，最先发送的是物理层（PHY）的帧头，而这个帧头的前半部分就是我们之前提到的前导码（Preamble）。
前导码中包含了一段接收机 *事先就知道* 的同步序列，接收机正是利用它来找到一帧的起始位置的。

.. image:: images/wifi-frame_zh.svg
   :scale: 60 %
   :align: center
   :alt: Wi-Fi 帧的结构，帧开头是物理层帧头中的前导码。

在接收端检测一段已知序列其实很简单。
一个很常用也很直观的做法，就是将接收到的采样点和已知的同步序列做互相关（Cross-Correlation）。
当我们恰好滑到这段序列所在的位置时，相当于在拿这段序列和它自己做相关，也就是自相关（Autocorrelation），只不过其中一份叠加了噪声。

因此，我们通常会挑选自相关特性比较好的序列作为前导码。比如，我们希望它的自相关结果在延迟为 0 的地方有一个很高的尖峰，而在其他地方都没有明显的峰值。
巴克码（Barker Code）就是这样一个例子。802.11（Wi-Fi）在 1 Mbps 和 2 Mbps 速率下使用了下面这个长度为 11 的巴克序列：

.. code-block::

    +1 +1 +1 −1 −1 −1 +1 −1 −1 +1 −1

你可以把它看作 11 个 BPSK 符号。在 Python 中，看看这段序列的自相关结果非常简单：

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    x = [1,1,1,-1,-1,-1,1,-1,-1,1,-1]
    plt.plot(np.correlate(x,x,'same'),'.-')
    plt.grid()
    plt.show()

.. image:: ../_images/barker-code.svg
   :align: center
   :target: ../_images/barker-code.svg
   :alt: 长度为 11 的巴克码的自相关，延迟为 0 时取值为 11，其余各点的值为 0 或 -1。

可以看到，正中间的值是 11（恰好是序列的长度），而在其他所有延迟处，值要么是 -1，要么是 0。
相当于我们把 11 个符号的能量都累积了起来，在互相关的输出中形成了一个只有 1 比特宽的尖峰。用它来找一帧的起始位置再合适不过了！

在实际应用中，检测一帧的起始位置最难的地方，往往在于选取一个合适的门限。
毕竟，我们不希望其他通信协议的帧也触发这个检测。因此，除了做互相关之外，通常还得对功率进行某种形式的归一化处理，这里我们就不展开讨论了。

选取门限时，我们需要在检测概率（Probability of Detection）和虚警概率（Probability of False Alarm）之间进行权衡。
偶尔出现几次虚警倒也没什么，别忘了帧头本身还携带了一些信息。等到我们尝试解码帧头，发现 CRC 校验没有通过，很快就能判断出刚才接收到的并不是我们要找的帧。
但如果一帧数据真的来了，你却没检测到，那这一帧可就丢了。

另一种自相关特性很好的序列是 LTE 中用到的 Zadoff-Chu 序列。
它有一个很有意思的特点，我们可以找到这样一组序列，其中每个序列和它自己做相关时都有一个很明显的尖峰，而拿两个不同的序列做相关时，却不会出现同样高的尖峰（即它们还具有很好的互相关特性）。
利用这一点，我们可以给不同的基站分配不同的序列。这样一来，你的手机在找到一帧的起始位置的同时，还能知道自己收到的是哪个基站发来的信号。

******************************************
同步的完整 Python 示例代码
******************************************

本章的完整 Python 示例可以在 `这里 <https://raw.githubusercontent.com/777arc/PySDR/refs/heads/master/figure-generating-scripts/sync_chapter_only_full_example.py>`__ 找到，和前面折叠起来的 “完整的 Python 示例” 基本一样，只不过拆分成了几个代码单元。
你也可以直接在浏览器中 `打开这个 marimo 笔记本 <../../marimo/sync_chapter_only_full_example.html>`__ 来运行这些代码，无需安装任何软件。
