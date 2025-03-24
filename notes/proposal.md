# Thesis Proposal

## Introduction
Job shop scheduling is a widely studies topic in the (mixed) linear programming
field. It has a range of applications, which previous studies have shown.
In the last decades the field has undergone major changes. Initially JSSPs
were solved through exact methods and scheduling strategies. However, with
the rise of the computers meta-heuristics such as genetic algorithms, simulated
annealing, and ant colony optimization became more popular. In the last few years
another change has occured, with the rise of deep learning and reinforcement
learning, and the proposal of successfull deep reinforcement learning algorithms
such as AlphaGo, AlphaZero etc.

However, also the robust job shop scheduling has seen a rise in popularity.
Companies and academics have realised that the traditional job shop scheduling
methods are not robust enough to handle the uncertainties in the real world.
There are two main ways to handle robustness in job shop scheduling. The first
is to use simulation, where a schedule is tested against different scenarios
to determine how robust it is. The second is to use surrogate measures, which
are quick to calculate and give an estimate on how good a schedule is 
(Grumbach et. al, 2024). There are many different surrogate measures that can
be used, common ones are the average total slack time and potential critical
operations (Xiao et. al, 2017). Other ones have also been proposed, but the
idea is to find quickly computable measures that are supposedly correlated
with a robust schedule.

## Research question
How can we use machine learning methods to help solve the robust job shop
scheduling problem?

## Methodology
The idea is based on the notion that there are two types of robustness 
techniques that can be used. The idea is to build 
(or improve an already existing) reinforcement learning algorithm to create 
schedules. We then do simulation on these schedules and create features
based on how the schedule looks. These features could be surrogate measures, or
other features that can quickly be calculated from the schedule. 

We then train a machine learning model (linear regression, random forest,
neural network etc.) to predict the robustness that we get from the simulation.
We can then train the reinforcement learning model again, using this machine
learning model as part of the critic. This way we create a robust job shop
scheduling algorithm that benefits from both the efficiency of surrogate
measures (and other derived features) and the accuracy of simulation.

### Potential alternative
Another way is to do the machine learning training while also training the
reinforcement learning model. This increases complexity, but could potentially
lead to better computational performance. This approach can be compared to
bootstrapping in reinforcement learning.


## Data and/or Expected Results
There will be data available from the company that I will be working with. This
includes a basic factory with a bill of materials, products, machines, and
production orders. Furthermore, there are a benchmarks/data sets available that
are standardised in the field, like [this](http://jobshop.jjvh.nl) collection.

The idea of the study is to find a way to combine the main two methods of
robust job shop scheduling. Hopefully, this results in performant, efficent,
and robust schedules.

## Timetable
There will be approximately a meeting every one to two weeks with the
supervisor.
### April
#### 1st half
- Literature review
- Find framework for reinforcement learning algorithms
- Choose initial surrogate measures
- Choose simulation scenarios (together with company and based on literature)
#### 2nd half
- (start) Implement reinforcement learning algorithm
- Start introduction

### May
#### 1st half
- Finish literature review
- Write methodology
- Finish reinforcement learning algorithm
- Create simulation scenarios
#### 2nd half
- Train machine learning model
- Combine reinforcement learning and machine learning
- (if time permits) Implement alternative reinforcement learning algorithm with
  bootstrapping.
- (start) Write results

### June
#### 1st half
- Write results
- Write discussion
- Prepare presentation and present
#### 2nd half
- Final proofreading
- Submit thesis

## Literature
Caldeira, R. H., & Gnanavelbabu, A. (2021). A simheuristic approach for the
flexible job shop scheduling problem with stochastic processing times.
_Simulation_, 97(3), 215-236.

Grumbach, F., Müller, A., Reusch, P., & Trojahn, S. (2024). Robust-stable 
scheduling in dynamic flow shops based on deep reinforcement learning. _Journal
of Intelligent Manufacturing_, 35(2), 667-686.

Jamili, A. (2016). Robust job shop scheduling problem: Mathematical models,
exact and heuristic algorithms. _Expert systems with Applications_, 55, 341-350.

Xiao, S., Sun, S., & Jin, J. (2017). Surrogate measures for the robust
scheduling of stochastic job shop scheduling problems. _Energies_, 10(4), 543.

## Administration
I am enrolled in the course: Master's Thesis Business Analytics


