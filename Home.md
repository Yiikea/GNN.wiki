# A gentle introduction to GNN

> 全文链接：[https://distill.pub/2021/gnn-intro/](https://distill.pub/2021/gnn-intro/)

## 1. 引言

### 图简介

图：表示实体（结点）间的关系（边）

用向量表示：

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled.png)

有向图、无向图

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%201.png)

### 图像表示成图

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%202.png)

每一个像素点代表一个节点

### 文本表示出成图

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%203.png)

有向图

### 其他表示的例子

分子

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%204.png)

社会关系

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%205.png)

引用图（有向图）

总结

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%206.png)

## 2. 什么样的问题具有图结构数据？

### 图层面

分类

### 节点层面

图像分割，其中我们试图标记图像中每个像素的角色。对于文本，类似的任务是预测句子中每个单词的词性(例如名词、动词、副词等)。

### 边层面

节点间的边的属性（关系）

## 3. 图用于机器学习的挑战

Graphs have up to four types of information that we will potentially want to use to make predictions: nodes, edges, global-context and connectivity.

节点、边、全局属性：向量

连接性：邻接矩阵（问题：太大、邻接矩阵的不同表示必须得到相同结果）—解决方案：邻接列表

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%207.png)

第i个边表示所连接的两个节点

## 4. 图神经网络

**A GNN is an optimizable transformation on all attributes of the graph (nodes, edges, global-context) that preserves graph symmetries (permutation invariances).**
GNN是在图上所有属性进行优化变换并且保留图的对称属性

We’re going to build GNNs using the “message passing neural network” framework.

GNNs adopt a “graph-in, graph-out” architecture. 连接性不会改变

### 最简单的GNN

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%208.png)

每一个属性对应一个MLP（多层感知机，全连接、sigmoid），三个MLP构成一个层

### 通过pooling信息预测

节点预测

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%209.png)

没有向量的节点预测：pooling技术：所有边和全局向量相加，作为该节点向量

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2010.png)

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2011.png)

汇聚层

有节点，无边的信息：同上

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2012.png)

有节点，无全局信息：相加

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2013.png)

总结

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2014.png)

### 图部分间的信息传递

目的：解决连接信息没有利用的问题

*消息传递：我们来想象人类学习知识的过程，在自身具有一定知识的基础上，我们会想要从周围的伙伴那里学习到更多的知识，然后将伙伴给予的信息与自身已有的知识组合起来，更新并获得更高阶的知识，这个过程就是一个消息传递过程。

将该节点及其邻居向量相加，再送入MLP

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2015.png)

总结：

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2016.png)

### 学习边的表示

不仅在预测层前做，而是更早：

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2017.png)

前后顺序会影响

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2018.png)

### 添加全局信息

目的：解决 大而稀疏的图 找到结果步数太长的问题

master node：和所有的点/边相连（U）

因此，汇聚边的信息给点时，U的信息也要汇聚：

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2019.png)

总结

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2020.png)

## GNN playground

模型越大越好

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2021.png)

结点维数

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2022.png)

层数

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2023.png)

采用不同的聚合类型

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2024.png)

传递消息方式

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2025.png)

## 相关技术

### 其他图的类型

一个顶点对应多个边/分层图（一个顶点是一个子图）

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2026.png)

### 图的采样和batch

采样的原因，最后顶点的计算需要所有中间信息，计算量过大；每次采一个小图

随机选点找邻居、随机选择路径、前两者结合、一个点找k近邻

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2027.png)

batch原因：逐个更新结点计算量太小，挑战是每个点邻居数不同

### Inductive bias

GNN假设：图的对称性

### 不同汇聚方法的比较

没有最好的，一定情况下无法区分

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2028.png)

### GCN

可以把最后节点看成大小为k的子图

### 边和点的对偶

### GAT

引入注意力机制的原因：顶点的权重与位置无关，而与顶点间向量的关系

![Untitled](A%20gentle%20introduction%20to%20GNN%207ef90a1bc8044c1da0192176c448ef1f/Untitled%2029.png)

### 图的可解释性

### 图的拓扑建模