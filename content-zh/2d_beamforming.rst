.. _2d-beamforming-chapter:

##########################
二维波束成形
##########################

.. raw:: html
   :file: includes/navigation.html

在上一章中，我们学习了如何使用一维天线阵列进行波束成形和到达方向（DOA）估计。
如果把这些天线排成几行几列，又该如何进行波束成形和 DOA 估计呢？
我们将从一个简单的矩形阵列入手，推导出导向矢量的表达式，并实现一个 MVDR 波束成形器。
接下来，我们将处理一组用 3 × 5 的天线阵列实际采集到的数据。
最后，你可以通过一个交互式的小工具来看看阵元的排列方式和阵元间距对波束成形有什么影响。

*************************************
矩形阵列与二维波束成形
*************************************

将阵元排列成若干行和列，我们就得到了一个矩形阵列（Rectangular Array），它是一种平面阵列（Planar Array）。
虽然多了一个维度，问题变得稍微复杂了一些，但基本原理都是一样的。
最麻烦的可能反而是如何把结果画出来（比如，之前用一张简单的极坐标图就可以了，现在我们可能得画一张三维曲面图）。

既然天线阵列变成了二维的，我们是不是也要把之前用到的所有数组都增加一个维度呢？
其实并不需要。例如，我们仍然可以用一个由复数组成的一维数组来存放权重。
不过，现在我们需要描述每个阵元在平面上的位置了。
我们仍然使用 :code:`theta` 表示方位角（Azimuth），同时引入另一个角度 :code:`phi` ，即俯仰角（Elevation）。
球坐标系有很多种定义方式，这里我们采用下图中的定义。

.. image:: images/Spherical_Coordinates_zh.svg
   :align: center
   :target: ../_images/Spherical_Coordinates_zh.svg
   :alt: 球坐标系中的方位角 θ 和俯仰角 φ。方位角从 y 轴正方向算起，俯仰角从水平面算起。

根据上图，指向这个方向的单位向量在 x、y 和 z 轴上的分量分别为

.. math::

 x = \sin(\theta) \cos(\phi)

 y = \cos(\theta) \cos(\phi)

 z = \sin(\phi)

接下来我们要用到一个更为通用的导向矢量公式，无论阵元如何排列都可以使用它。

.. math::

   s = e^{2j \pi \boldsymbol{p} u / \lambda}

其中， :math:`\boldsymbol{p}` 是一个 :code:`Nr x 3` 的矩阵，每一行存放一个阵元的 x、y 和 z 坐标，单位为米。
:math:`u` 是一个指向我们感兴趣的方向的单位向量，我们把它的 x、y 和 z 分量写成一个 :code:`3 x 1` 的列向量。
用 Python 来实现也很简单。

.. code-block:: python

 def steering_vector(pos, dir):
     #                           Nrx3  3x1
     return np.exp(2j * np.pi * pos @ dir / wavelength) # 返回一个 Nr x 1 的列向量

为了和上一章的内容联系起来，我们先把这个公式用在一个只有 4 个阵元的均匀线阵（ULA）上。
这里我们直接用米来表示阵元间距 :code:`d` ，之前则是用波长的倍数来表示的。
我们沿着 y 轴依次摆放这 4 个阵元。

.. code-block:: python

 Nr = 4
 fc = 5e9
 wavelength = 3e8 / fc
 d = 0.5 * wavelength # 单位为米

 # 虽然均匀线阵沿 y 轴摆放，我们仍然用 (x, y, z) 来表示每个阵元的位置
 pos = np.zeros((Nr, 3)) # 每一行存放一个阵元的 x、y 和 z 坐标，单位为米
 for i in range(Nr):
     pos[i,0] = 0     # x 坐标
     pos[i,1] = d * i # y 坐标
     pos[i,2] = 0     # z 坐标

从上往下看，这个均匀线阵如下图所示。这里以 :math:`\theta = 20^\circ` 为例。

.. image:: images/2d_beamforming_ula_zh.svg
   :align: center
   :target: ../_images/2d_beamforming_ula_zh.svg
   :alt: 均匀线阵的俯视图。4 个阵元沿 y 轴排列，红色箭头和 y 轴正方向的夹角为 20°。

现在只剩下一个问题了，如何由方位角 :code:`theta` 得到这里的 :code:`dir` 呢？
回过头来看一下本章开头的公式。如果我们只考虑水平面内的方向，那么 :math:`\phi = 0` ，对应的单位向量为 :math:`[\sin(\theta), \cos(\theta), 0]^T` 。
由于所有阵元都在 y 轴上，它们的 x 和 z 坐标均为 0，因此在计算 :code:`pos @ dir` 时，只有 :code:`dir` 的 y 分量起作用。
所以在这个例子中，我们只要写成 :code:`dir = np.asmatrix([0, np.cos(theta_i), 0]).T` 就可以得到相同的导向矢量了。

（译者注：这里的 :code:`dir` 只保留了单位向量在 y 轴上的分量，它本身不一定是单位向量。）

你可能会问，为什么上一章的公式中用的是 :math:`\sin(\theta)` ，这里却变成了 :math:`\cos(\theta)` 呢？
看看上图，这里的角度是从线阵所在的 y 轴算起的，而上一章的角度是从垂直于线阵的方向算起的。
如果我们把这 4 个阵元沿 x 轴摆放，那么起作用的就是单位向量的 x 分量，也就是之前用到的 :math:`\sin(\theta)` 了。

不妨自己试一下，在 0° 到 360° 之间任意选一个角度赋给 :code:`theta_i` （别忘了转换成弧度！），用上面的代码计算出 :code:`dir` ，然后调用 :code:`steering_vector(pos, dir)` ，得到的应该是一个 :code:`4 x 1` 的列向量。

下面我们来看看二维的情况。
我们将阵列竖直放在 X-Z 平面上，使阵列的正前方（Boresight）朝向 y 轴正方向（ :math:`\theta = 0` ， :math:`\phi = 0` ）。
阵元间距和之前一样，只不过这次我们一共有 16 个阵元。

.. code-block:: python

 # 4 x 4 的矩形阵列，一共有 16 个阵元，阵元间距为半个波长
 Nr = 16

 # 将阵列放在 X-Z 平面上，仍然用 x、y 和 z 坐标表示阵元的位置，单位为米
 pos = np.zeros((Nr,3))
 for i in range(Nr):
     pos[i,0] = d * (i % 4)  # x 坐标
     pos[i,1] = 0            # y 坐标
     pos[i,2] = d * (i // 4) # z 坐标

从阵列的正前方看，这个 4 × 4 的矩形阵列如下图所示。

.. image:: images/2d_beamforming_element_pos_zh.svg
   :align: center
   :target: ../_images/2d_beamforming_element_pos_zh.svg
   :alt: 16 个阵元在 X-Z 平面上排成 4 行 4 列，水平和竖直方向上的阵元间距均为半个波长。

假设我们想让波束指向某个方位角 :math:`\theta` 和俯仰角 :math:`\phi` ，我们仍然可以使用刚才的导向矢量公式。
只不过这一次，我们需要同时用到这两个角度，根据本章开头的公式计算出相应的单位向量。

.. code-block:: python

 # 任意选取一个方向
 theta = np.deg2rad(60) # 方位角
 phi = np.deg2rad(30) # 俯仰角

 # 根据前面定义的球坐标系计算单位向量
 def get_unit_vector(theta, phi):  # 角度以弧度为单位
     return np.asmatrix([np.sin(theta) * np.cos(phi), # x 分量
                         np.cos(theta) * np.cos(phi), # y 分量
                         np.sin(phi)]).T              # z 分量

 dir = get_unit_vector(theta, phi)
 # dir 是一个 3 x 1 的列向量
 # [[0.75     ]
 #  [0.4330127]
 #  [0.5      ]]

接下来就可以使用之前定义的函数计算导向矢量了。

.. code-block:: python

 s = steering_vector(pos, dir)

 # 使用常规波束成形器，即直接将导向矢量作为权重
 w = s # 16 x 1 的权重向量

你可能注意到了，从一维线阵到二维面阵，我们用到的数组的维度其实都没有变。
现在单位向量的 x、y 和 z 分量都可以不为 0，但导向矢量的公式还是原来的公式，权重也仍然可以用一个列向量来表示。
也许你很想把这 16 个权重也排列成 4 行 4 列，这样看起来和天线阵列的形状正好相同。
其实完全没有必要，像上面那样把它们排成一列反而更方便。每个阵元对应一个权重，只要权重的排列顺序与 :code:`pos` 中阵元的排列顺序一致就可以了。

要画出这组权重所对应的方向图就稍微麻烦一些了，因为我们需要画一张三维曲面图或是二维热力图。
下面的代码分别对 :code:`theta` 和 :code:`phi` 进行扫描，将每一组方位角和俯仰角对应的响应存放在一个二维数组中，最后用 :code:`imshow()` 把它画出来。
图中的红点标出了我们之前选取的方向。

.. code-block:: python

    resolution = 100 # 沿每个方向扫描的点数
    theta_scan = np.linspace(-np.pi/2, np.pi/2, resolution) # 方位角
    phi_scan = np.linspace(-np.pi/4, np.pi/4, resolution) # 俯仰角
    results = np.zeros((resolution, resolution)) # 用二维数组存放扫描结果
    for i, theta_i in enumerate(theta_scan):
        for j, phi_i in enumerate(phi_scan):
            a = steering_vector(pos, get_unit_vector(theta_i, phi_i)) # 该方向上的导向矢量
            results[i, j] = np.abs(w.conj().T @ a)[0,0] # 取响应的幅度，这里使用线性坐标看得更清楚
    plt.imshow(results.T, extent=(theta_scan[0]*180/np.pi, theta_scan[-1]*180/np.pi, phi_scan[0]*180/np.pi, phi_scan[-1]*180/np.pi), origin='lower', aspect='auto', cmap='viridis')
    plt.colorbar(label='响应幅度（线性）')
    plt.scatter(theta*180/np.pi, phi*180/np.pi, color='red', s=50) # 用红点标出前面选取的方位角和俯仰角
    plt.xlabel('方位角（度）')
    plt.ylabel('俯仰角（度）')
    plt.show()

.. image:: images/2d_beamforming_2dplot_zh.svg
   :align: center
   :target: ../_images/2d_beamforming_2dplot_zh.svg
   :alt: 4 × 4 矩形阵列的方向图。横轴为方位角，纵轴为俯仰角，红点对应方位角 60°、俯仰角 30°。

现在我们来仿真一下各个阵元实际接收到的采样点。这次我们加入两个来自不同方向的单音干扰信号。

.. code-block:: python

 N = 10000 # 每个阵元要仿真的采样点数

 jammer1_theta = np.deg2rad(-30)
 jammer1_phi = np.deg2rad(10)
 jammer1_dir = get_unit_vector(jammer1_theta, jammer1_phi)
 jammer1_s = steering_vector(pos, jammer1_dir) # Nr x 1
 jammer1_tone = np.exp(2j*np.pi*0.1*np.arange(N)).reshape(1,-1) # 转换为行向量

 jammer2_theta = np.deg2rad(10)
 jammer2_phi = np.deg2rad(50)
 jammer2_dir = get_unit_vector(jammer2_theta, jammer2_phi)
 jammer2_s = steering_vector(pos, jammer2_dir)
 jammer2_tone = np.exp(2j*np.pi*0.2*np.arange(N)).reshape(1,-1) # 转换为行向量

 noise = np.random.normal(0, 1, (Nr, N)) + 1j * np.random.normal(0, 1, (Nr, N)) # 复高斯噪声
 r = jammer1_s @ jammer1_tone + jammer2_s @ jammer2_tone + noise # 得到一个 16 x 10000 的矩阵，每一行是一个阵元接收到的采样点

我们不妨再试一下 MVDR 波束成形器。
假设我们仍然想把波束指向前面选取的方向（对应的单位向量还保存在 :code:`dir` 中），那么权重可以这样计算。

.. code-block:: python

 s = steering_vector(pos, dir) # 16 x 1
 R = np.cov(r) # 协方差矩阵，大小为 16 x 16
 Rinv = np.linalg.pinv(R)
 w = (Rinv @ s)/(s.conj().T @ Rinv @ s) # MVDR/Capon 公式

要知道这组权重是否合理，除了画一张不太容易读数的三维方向图以外，还有一个简单的办法。
我们可以直接计算波束成形器在几个不同方向上的响应，并用 dB 来表示。先来看看波束所指的方向。

.. code-block:: python

 # 先看看方位角为 60°、俯仰角为 30° 的方向（对应的单位向量保存在 dir 中）
 a = steering_vector(pos, dir) # 该方向上的导向矢量
 resp = w.conj().T @ a # 结果是一个标量
 print("波束所指方向上的响应为", 10*np.log10(np.abs(resp)[0,0]), 'dB')

（译者注：英文原版在前面的热力图中将响应幅度 :math:`|w^H a|` 标成了 “Power [linear]” 。
原作者在这里使用 :math:`10\log_{10}|w^H a|` 得到了下表中的数值。通常将幅度换算成 dB 时，应使用 :math:`20\log_{10}|w^H a|` 。）

结果为 0 dB，这正是我们所期望的，因为 MVDR 要保证在我们感兴趣的方向上增益为 1。
下面我们再来看看两个干扰信号所在的方向，随意选取的一个方向，以及与我们感兴趣的方向相差 1° 的情况。
只需要改变上面代码中的 :code:`dir` ，保持权重不变，就可以得到下表中的结果。

.. list-table::
   :widths: 70 30
   :header-rows: 1

   * - 方向
     - 按上述代码计算的响应
   * - :code:`dir` （计算 MVDR 权重时选取的方向）
     - 0 dB
   * - 干扰信号 1
     - -17.488 dB
   * - 干扰信号 2
     - -18.551 dB
   * - 方位角 :math:`\theta` 和俯仰角 :math:`\phi` 均与 :code:`dir` 相差 1°
     - -0.00683 dB
   * - 随意选取的一个方向
     - -10.591 dB

由于我们在仿真接收信号时加入了随机噪声，而协方差矩阵 :code:`R` 又是用这些采样点计算出来的，所以你得到的结果可能和上表稍有不同。
这里我们主要关注的是，两个干扰信号所在的方向上都出现了零陷（Null），因此增益很低。
即使方位角和俯仰角都偏了 1°，我们仍然处于主瓣内，增益只比 0 dB 略低一点。
至于随意选取的那个方向，增益通常会低于 0 dB，但又高于两个零陷处的增益。每次仿真时这个值都可能相差很大。

注意，MVDR 波束成形器在我们感兴趣的方向上将增益固定为 1（0 dB）。
如果使用常规波束成形器，即直接令 :code:`w = s` ，那么这个方向上的响应幅度就等于阵元个数 :math:`N_r` 。
按照上面代码中的计算方式，我们得到的是 :math:`10 \log_{10}(N_r)` ，对于这个有 16 个阵元的阵列来说，大约为 12 dB。
比较两个波束成形器的输出时，别忘了它们的权重是如何归一化的。

本节的完整代码可以在 `这里 <https://github.com/777arc/PySDR/blob/master/figure-generating-scripts/doa_2d.py>`_ 找到。

**********************************************
处理二维阵列实际接收到的信号
**********************************************

本节我们来处理一组由 `Jon Kraft <https://www.youtube.com/@jonkraft>`_ 使用一个 3 × 5 的数字阵列采集到的数据。
这个阵列是基于 Analog Devices 的 `QUAD-MxFE <https://www.analog.com/en/resources/evaluation-hardware-and-software/evaluation-boards-kits/quad-mxfe.html#eb-overview>`_ 平台搭建的。
它最多支持 16 个发射通道和 16 个接收通道（我们只用到了其中的 15 个接收通道）。
下面几张照片展示了实验时的情形，图中标出了各个发射机的位置。

.. image:: images/2d_array_ladder_pic_zh.svg
   :align: center
   :target: ../_images/2d_array_ladder_pic_zh.svg
   :alt: 使用 Analog Devices 的 QUAD-MxFE 平台搭建的 3 × 5 数字阵列，以及实验中各个发射机的位置。

你可以通过下面的链接下载两组 IQ 采样数据。
录制第一组数据时，我们只打开了位于阵列正前方的发射机 C，这组数据将用于校准阵列。
录制第二组数据时，我们打开了位于两个不同方向上的发射机 B 和 D，稍后我们会用这组数据来测试波束成形和 DOA 估计的效果。

- `只有 C 发射时的 IQ 数据 <https://github.com/777arc/RADAR-2025-Beamforming-Labs/raw/refs/heads/main/Lab%207%20-%202D%20Rectangular%20Array/C_only_capture1.npy>`_
- `B 和 D 同时发射时的 IQ 数据 <https://github.com/777arc/RADAR-2025-Beamforming-Labs/raw/refs/heads/main/Lab%207%20-%202D%20Rectangular%20Array/DandB_capture1.npy>`_

QUAD-MxFE 的中心频率设置为 2.8 GHz，每个发射机都在我们所观测的带宽内发射一个简单的单音信号。

你可能会问，采样率是多少呢？
有趣的是，这里我们并不需要知道采样率！接下来要用到的几种阵列信号处理方法都不依赖于采样率，只要我们感兴趣的信号落在接收机的基带带宽内就可以了。
但我们需要知道中心频率，因为信号到达不同阵元时的相位差取决于信号的频率和到达角。
这和之前大多数的信号处理恰好相反，那时我们通常需要知道采样率，却并不关心中心频率。

在 Python 中，我们可以用下面的代码读入这两组数据。

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt

    r = np.load("DandB_capture1.npy")[0:15] # 第 16 个通道没有连接天线，不过采样点还是被记录下来了
    r_cal = np.load("C_only_capture1.npy")[0:15] # 只打开发射机 C（位于阵列的正前方）

相邻两副天线之间的间距为 0.051 米。
和之前一样，我们用每个阵元的 x、y 和 z 坐标（单位为米）来表示它的位置。
由于这个阵列是竖直安装的（阵列的正前方沿水平方向），我们把它放在 X-Z 平面上。

.. code-block:: python

    fc = 2.8e9 # 中心频率，单位为 Hz
    d = 0.051 # 阵元间距，单位为米
    wavelength = 3e8 / fc
    Nr = 15
    rows = 3
    cols = 5

    # 每个阵元的 x、y 和 z 坐标，单位为米
    pos = np.zeros((Nr, 3))
    for i in range(Nr):
        pos[i,0] = d * (i % cols)  # x 坐标
        pos[i,1] = 0 # y 坐标
        pos[i,2] = d * (i // cols) # z 坐标

    # 画出每个阵元的位置
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.scatter(pos[:,0], pos[:,1], pos[:,2], 'o')
    # 标出每个阵元的编号
    for i in range(Nr):
        ax.text(pos[i,0], pos[i,1], pos[i,2], str(i), fontsize=10)
    plt.xlabel("x 坐标（米）")
    plt.ylabel("y 坐标（米）")
    ax.set_zlabel("z 坐标（米）")
    plt.grid()
    plt.show()

图中标出了每个阵元的编号。这些编号和我们刚刚读入的两组 IQ 数据 :code:`r` 和 :code:`r_cal` 中各个通道的顺序是一一对应的。

.. image:: images/2d_array_element_positions_zh.svg
   :align: center
   :target: ../_images/2d_array_element_positions_zh.svg
   :alt: 3 行 5 列共 15 个阵元在 X-Z 平面上的位置，编号从 0 到 14，对应于 IQ 数据中的 15 个通道。

校准时我们只需要用到 :code:`r_cal` 。还记得吗？录制这组数据时，我们只打开了阵列正前方的那台发射机。
假设发射机恰好位于阵列的正前方，而且阵列已经校准好了，那么每个阵元接收到的信号应该都是一样的，即具有相同的相位和幅度。
但实际上，由于阵列、电缆和天线等并不理想，各个阵元接收到的信号在相位和幅度上都会有一些偏差。
校准的目的就是找出这些偏差，这样我们就可以在处理 :code:`r` 之前先补偿掉这些偏差。

校准的方法有很多种，这里我们采用的方法需要对协方差矩阵（Covariance Matrix）进行特征值分解。
协方差矩阵是一个 :code:`Nr x Nr` 的方阵，其中 :code:`Nr` 为接收阵元的个数。
在理想情况下，最大特征值对应的特征向量就代表了我们接收到的那个信号。
取出这个特征向量中各个元素的相位，再以第一个阵元的相位为参考，就可以得到各个阵元相对于第一个阵元的相位偏移了。
至于幅度校准，我们甚至不需要用到这个特征向量，只要计算出每个阵元接收信号的平均幅度就可以了。

.. code-block:: python

    # 计算协方差矩阵，大小为 Nr x Nr（省略了归一化系数）
    R_cal = r_cal @ r_cal.conj().T

    # 进行特征值分解，v[:,i] 是特征值 w[i] 对应的特征向量
    w, v = np.linalg.eig(R_cal)

    # 画出特征值，看看是不是只有一个特征值明显大于其余的特征值
    w_dB = 10*np.log10(np.abs(w))
    w_dB -= np.max(w_dB) # 归一化
    fig, (ax1) = plt.subplots(1, 1, figsize=(7, 3))
    ax1.plot(w_dB, '.-')
    ax1.set_xlabel('序号')
    ax1.set_ylabel('特征值（dB）')
    plt.show()

    # 使用最大特征值所对应的特征向量进行相位校准
    v_max = v[:, np.argmax(np.abs(w))]
    mags = np.mean(np.abs(r_cal), axis=1)
    mags = mags[0] / mags # 以第一个阵元的幅度为参考
    phases = np.angle(v_max)
    phases = phases[0] - phases # 以第一个阵元的相位为参考
    cal_table = mags * np.exp(1j * phases)
    print("校准表", cal_table)

下图是我们得到的所有特征值。
我们希望看到有且仅有一个很大的特征值，其余的都很小，这和我们只接收到一个信号的情况相符。
如果存在其他干扰信号或多径效应，校准的效果就会变差。

.. image:: images/2d_array_eigenvalues_zh.svg
   :align: center
   :target: ../_images/2d_array_eigenvalues_zh.svg
   :alt: 校准时得到的 15 个特征值。以最大的特征值为 0 dB，其余 14 个特征值都比它小得多。

得到的校准表如下所示。
每个阵元对应一个复数，用来补偿这个阵元的幅度和相位偏差（这里用直角坐标来表示复数会比用极坐标方便一些）。
由于我们用第一个阵元作为参考，所以校准表中的第一个数始终为 :code:`1.0 + 0.j` ，其余各项的顺序和 :code:`pos` 中阵元的顺序相同。

.. code-block:: text

    [1.        +0.j          0.99526771+0.76149029j -0.91754588-0.66825262j
    -0.96840297+0.37251012j  0.87866849+0.40446665j  0.56040169+1.50499875j
    -0.80109196-1.29299264j -1.28464742-0.31133052j  1.26622038+0.46047599j
     2.01855809+9.77121302j -0.29249322-1.09413205j -1.0372309 -0.17983522j
    -0.70614339+0.78682873j -0.75612972+5.67234809j  1.00032754-0.60824109j]

对于使用这个阵列采集到的任意一组 IQ 数据，只要把每个阵元接收到的所有采样点乘以校准表中对应的那个复数，就可以完成校准了。

.. code-block:: python

    # 用校准表对 r 进行校准
    for i in range(Nr):
        r[i, :] *= cal_table[i]

顺便提一下，这就是为什么我们之前在计算校准表时要写成 :code:`mags[0] / mags` 和 :code:`phases[0] - phases` 。
如果把顺序反过来，这里就要对每个采样点做一次除法了。相比之下，我们更愿意做乘法。

接下来，我们将使用上一章介绍过的 MUSIC 算法来进行 DOA 估计。
我们仍然使用本章开头定义的 :code:`get_unit_vector()` 和 :code:`steering_vector()` 函数来计算各个扫描方向对应的导向矢量，然后用 MUSIC 算法估计出 :code:`r` 中两个信号各自的到达方向。

.. code-block:: python

    # 使用 MUSIC 算法进行 DOA 估计
    resolution = 400 # 沿每个方向扫描的点数
    theta_scan = np.linspace(-np.pi/2, np.pi/2, resolution) # 方位角
    phi_scan = np.linspace(-np.pi/4, np.pi/4, resolution) # 俯仰角
    results = np.zeros((resolution, resolution)) # 用二维数组存放扫描结果
    R = np.cov(r) # 协方差矩阵，大小为 15 x 15
    Rinv = np.linalg.pinv(R)
    expected_num_signals = 4
    w, v = np.linalg.eig(R) # 进行特征值分解，v[:,i] 是特征值 w[i] 对应的特征向量
    eig_val_order = np.argsort(np.abs(w))
    v = v[:, eig_val_order] # 按特征值的模从小到大排列对应的特征向量
    V = np.zeros((Nr, Nr - expected_num_signals), dtype=np.complex64) # 较小的特征值所对应的特征向量张成噪声子空间
    for i in range(Nr - expected_num_signals):
        V[:, i] = v[:, i]
    for i, theta_i in enumerate(theta_scan):
        for j, phi_i in enumerate(phi_scan):
            dir_i = get_unit_vector(-1*theta_i, phi_i) # TODO：为什么要给方位角加上负号才能和实际情况相符？
            s = steering_vector(pos, dir_i) # 15 x 1
            music_metric = 1 / (s.conj().T @ V @ V.conj().T @ s)
            music_metric = np.abs(music_metric).squeeze()
            music_metric = np.clip(music_metric, 0, 2) # 处理 A、B、C、D 同时发射的数据时很有用
            results[i, j] = music_metric

    results = 10*np.log10(results) # 转换为 dB

    # 以第 5 百分位数为下限，低于这个值的都设为下限
    floor = np.percentile(results, 5)
    print("下限为", floor)
    results = np.maximum(results, floor)

（译者注：录制时只打开了两台发射机，原例中 :code:`expected_num_signals` 取的却是 4，因此代码用了 15 − 4 = 11 个特征向量来构成噪声子空间。原文没有说明取 4 的原因。）

由于我们使用的是二维阵列，扫描的结果也有两个维度。
我们可以把它画成三维曲面图，也可以画成二维热力图。两种方法我们都来试一下。
首先来画三维曲面图，分别用 x 轴和 y 轴表示方位角和俯仰角。

.. code-block:: python

    # 用三维曲面图表示 DOA 估计结果（方位角和俯仰角）
    fig, ax = plt.subplots(subplot_kw={"projection": "3d", "computed_zorder": False})
    surf = ax.plot_surface(np.rad2deg(theta_scan[:,None]), # type: ignore
                            np.rad2deg(phi_scan[None,:]),
                            results,
                            cmap='viridis')
    #ax.set_zlim(-10, results[max_idx])
    ax.set_xlabel('方位角 θ（度）')
    ax.set_ylabel('俯仰角 φ（度）')
    ax.set_zlabel('MUSIC 空间谱（dB）') # type: ignore
    fig.savefig('../_images/2d_array_3d_doa_plot.svg', bbox_inches='tight')
    plt.show()

.. image:: images/2d_array_3d_doa_plot_zh.svg
   :align: center
   :scale: 30%
   :target: ../_images/2d_array_3d_doa_plot_zh.svg
   :alt: 用三维曲面图表示 MUSIC 算法得到的空间谱。两个峰的位置分别对应两个信号的到达方向。

有的时候，要从三维图中读出具体的数值并不容易。
我们也可以使用 :code:`imshow()` 将相同的结果画成一张二维热力图。

.. code-block:: python

    # 将上面的结果画成一张二维热力图
    extent=(np.min(theta_scan)*180/np.pi,
            np.max(theta_scan)*180/np.pi,
            np.min(phi_scan)*180/np.pi,
            np.max(phi_scan)*180/np.pi)
    plt.imshow(results.T, extent=extent, origin='lower', aspect='auto', cmap='viridis') # type: ignore
    plt.colorbar(label='MUSIC 空间谱（dB）')
    plt.xlabel('方位角 θ（度）')
    plt.ylabel('俯仰角 φ（度）')
    plt.savefig('../_images/2d_array_2d_doa_plot.svg', bbox_inches='tight')
    plt.show()

.. image:: images/2d_array_2d_doa_plot_zh.svg
   :align: center
   :target: ../_images/2d_array_2d_doa_plot_zh.svg
   :alt: 横轴为方位角，纵轴为俯仰角。热力图中最亮的两个区域分别对应发射机 B 和 D 所在的方向。

（译者注：英文原版中，这张图的颜色条标的是 “Power [linear]”，但前面的代码已经将 MUSIC 空间谱转换成了 dB。）

现在我们很容易就能看出一共有两个发射机，也很容易从图中读出它们各自的方位角和俯仰角。
对照录制数据时两台发射机的摆放位置，我们可以看出估计的结果和实际情况是相符的。
至于它们的 *准确* 方位角和俯仰角，我们其实并没有测量过，因为这需要用到非常专业的设备。

作为练习，你可以试着分别用常规波束成形器和 MVDR 波束成形器来估计这两个信号的到达方向，然后把结果和 MUSIC 算法得到的结果进行比较。

本节的完整代码可以在 `这里 <https://github.com/777arc/PySDR/blob/master/figure-generating-scripts/2d_array_recording.py>`__ 找到。

*******************************
交互式相控阵设计工具
*******************************

下面这个小工具是由一位独立的相控阵工程师 `Jason Durbin <https://www.linkedin.com/in/jasondurbin/>`_ 开发的，非常感谢他允许我们将它嵌入到 PySDR 中。
你也可以访问他的 `项目主页 <https://jasondurbin.github.io/PhasedArrayVisualizer>`_ 或者了解一下他提供的 `咨询服务 <https://neonphysics.com/>`_ 。
在这里，你可以改变相控阵中阵元的排列方式、阵元间距以及波束的指向，还可以尝试通过加窗来降低旁瓣。

在使用这个工具之前，有几点需要注意。
这里我们假设各个阵元都是各向同性的。
不过在计算方向性系数（Directivity）时，假设天线只向前方的半个球面辐射（即没有后瓣），因此计算得到的方向性系数会比向整个球面均匀辐射时高出 3 dB，相当于单个阵元的增益为 3 dBi。

如果你想让方向图中的网格更细一些，可以增加 θ 和 φ、u 和 v 或者方位角和俯仰角的采样点数，具体取决于你选用的坐标系。
在相位图或衰减图中点击（或长按）某个阵元，就可以手动设置它的相位或衰减量（记得勾选 “启用手动设置”）。
在设置衰减量的弹窗里，你还可以停用这个阵元。
将鼠标悬停在二维远场方向图或阵元分布图上（在触摸屏上则直接点击），就能看到该位置对应的数值。

.. raw:: html

    <div id="pa-zh">
    <input type="text" id="pa-atten-manual" hidden />
    <input type="text" id="pa-phase-manual" hidden />
    <div class="text-group">
        <div class="pa-settings">
            <div id="pa-geometry-controls">
                <h3>阵列布局</h3>
            </div>
            <div>
                <h3>波束指向</h3>
                <select id="pa-steering-domain" style="width:100%;"></select>
                <div class="form-group" id="pa-theta-div">
                    <label for="pa-theta">θ（度）</label>
                    <input type="number" min="-90" max="90" value="0" id="pa-theta" name="pa-theta" />
                </div>
                <div class="form-group" id="pa-phi-div">
                    <label for="pa-phi">φ（度）</label>
                    <input type="number" min="-90" max="90" value="0" id="pa-phi" name="pa-phi" />
                </div>
            </div>
            <div>
                <h3>加窗</h3>
                <div class="form-group" id="pa-taper-sampling-div">
                    <label for="pa-taper-sampling">采样方式</label>
                    <select id="pa-taper-sampling">
                        <option label="沿 X 轴和 Y 轴">X &amp; Y</option>
                        <option label="沿径向">Radial</option>
                    </select>
                </div>
                <div id="pa-taper-x-group" style="margin: 5px 0px;"></div>
                <div id="pa-taper-y-group" style="margin: 5px 0px;"></div>
            </div>
            <div>
                <h3>量化</h3>
                <div class="form-group" id="pa-phase-bits-div">
                    <label for="pa-phase-bits">相位量化位数</label>
                    <input type="number" min="0" max="10" value="0" step="1" id="pa-phase-bits" name="pa-phase-bits" />
                </div>
                <div class="form-group" id="pa-atten-bits-div">
                    <label for="pa-atten-bits">衰减量化位数</label>
                    <input type="number" min="0" max="10" value="0" step="1" id="pa-atten-bits" name="pa-atten-bits" />
                </div>
                <div class="form-group" id="pa-atten-lsb-div">
                    <label for="pa-atten-lsb">衰减步长（dB）</label>
                    <input type="number" min="0" max="5" value="0.5" step="0.25" id="pa-atten-lsb" name="pa-atten-lsb" />
                </div>
                <div class="form-group" style="font-size:0.7em;font-style: italic;">
                    位数为 0 时不进行量化。
                </div>
            </div>
        </div>
        <div class="pa-update-div">
            <div style="display:flex; gap: 4px; justify-content: center;"><button id="pa-refresh">更新</button><button id="pa-reset">重置</button></div>
            <progress id="pa-progress" max="100" value="70"></progress>
            <div id="pa-status">正在加载……</div>
        </div>
    </div>
    <div class="canvas-grid">
        <div class="canvas-container">
            <div class="canvas-header"><h2>阵元相位</h2><span>&nbsp;</span></div>
            <div class="canvas-wrapper">
                <canvas id="pa-geometry-phase-canvas" class="canvas-grid"></canvas>
            </div>
            <div class="canvas-footer footer-group">
                <div>
                    <label for="pa-geometry-phase-colormap">配色</label>
                    <select id="pa-geometry-phase-colormap" name="pa-geometry-phase-colormap"></select>
                </div>
            </div>
        </div>
        <div class="canvas-container">
            <div class="canvas-header"><h2>阵元衰减</h2><span>&nbsp;</span></div>
            <div class="canvas-wrapper">
                <canvas id="pa-geometry-magnitude-canvas" class="canvas-grid"></canvas>
            </div>
            <div class="canvas-footer footer-group">
                <div>
                    <label for="pa-atten-scale">显示范围（dB）</label>
                    <input type="number" max="200" min="5" value="40" id="pa-atten-scale" name="pa-atten-scale">
                </div>
                <div>
                    <label for="pa-geometry-magnitude-colormap">配色</label>
                    <select id="pa-geometry-magnitude-colormap" name="pa-geometry-magnitude-colormap"></select>
                </div>
            </div>
        </div>
        <div class="canvas-container">
            <div class="canvas-header"><h2>二维辐射方向图</h2><span id="pa-directivity-max">&nbsp;</span></div>
            <div class="canvas-wrapper">
                <canvas id="pa-farfield-canvas-2d" class="canvas-grid"></canvas>
            </div>
            <div class="canvas-footer">
                <div class="footer-group">
                    <div>
                        <label for="pa-farfield-domain">坐标系</label>
                        <select id="pa-farfield-domain"></select>
                    </div>
                    <div>
                        <label for="pa-farfield-2d-scale">显示范围（dB）</label>
                        <input type="number" max="200" min="5" value="40" id="pa-farfield-2d-scale" name="pa-farfield-2d-scale">
                    </div>
                    <div>
                        <label for="pa-farfield-2d-colormap">配色</label>
                        <select id="pa-farfield-2d-colormap" name="pa-farfield-2d-colormap"></select>
                    </div>
                    <div>
                        <label for="pa-farfield-ax1-points">θ 采样点数</label>
                        <input type="number" min="11" max="513" value="257" size="6" id="pa-farfield-ax1-points" name="pa-farfield-ax1-points">
                    </div>
                    <div>
                        <label for="pa-farfield-ax2-points">φ 采样点数</label>
                        <input type="number" min="11" max="513" value="257" size="6" id="pa-farfield-ax2-points" name="pa-farfield-ax2-points">
                    </div>
                </div>
            </div>
        </div>
    </div>
    <div class="canvas-full">
        <div class="canvas-container">
            <div class="canvas-header"><h2>方向图截面</h2></div>
            <div class="canvas-wrapper">
                <canvas id="pa-farfield-canvas-1d"></canvas>
            </div>
            <div class="canvas-footer">
                <div class="canvas-legend">
                    <span class="legend-item" data-phi="0" data-v="0.0" data-az="0.0" data-visible="true">φ = 0°</span>
                    <span class="legend-item" data-phi="90" data-u="0.0" data-el="0.0" data-visible="true">φ = 90°</span>
                    <span style='font-size:0.8em'>点击图例可以隐藏或显示相应的曲线。</span>
                </div>
                <div>
                    <label for="pa-farfield-1d-scale">显示范围（dB）</label>
                    <input type="number" max="200" min="5" value="40" id="pa-farfield-1d-scale" name="pa-farfield-1d-scale">
                    <label for="pa-farfield-1d-colormap">配色</label>
                    <select id="pa-farfield-1d-colormap" name="pa-farfield-1d-colormap"></select>
                </div>
            </div>
        </div>
    </div>
    <div class="canvas-full">
        <div class="canvas-container">
            <div class="canvas-header"><h2>窗函数</h2></div>
            <div class="canvas-wrapper">
                <canvas id="pa-taper-canvas-1d"></canvas>
            </div>
            <div class="canvas-footer">
                <div class="canvas-legend">
                    <span class="legend-item" data-axis="x" data-visible="true">X 轴</span>
                    <span class="legend-item" data-axis="y" data-visible="true">Y 轴</span>
                    <span style='font-size:0.8em'>点击图例可以隐藏或显示相应的曲线。</span>
                </div>
                <div>
                    <label for="pa-taper-1d-colormap">配色</label>
                    <select id="pa-taper-1d-colormap" name="pa-taper-1d-colormap"></select>
                </div>
            </div>
        </div>
    </div>
    </div>

.. raw:: html
   :file: includes/phased_array.html
