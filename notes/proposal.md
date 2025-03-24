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

## Research question
How can we use machine learning methods to help solve the robust job shop
scheduling problem?

## Methodology

The idea is as follows. There are two types of robustness techniques that
can be used. The first is simulation, where a schedule is taken to test
different scenarios, to determine how robust it is. The second is to use
surrogate metrics, to give an estimate on how good a schedule is. The idea
is to build (or use) a (already existing?) reinforcement learning algorithm
to create schedules. We then simulate on these schedules and creates features
based on how the schedule looks. We then train a machine learning model
(linear regression, random forest, neural network etc.) to predict the
robustness from the features (these could be surrogate measures for example)
that we got when simulating. Lastly we train the reinforcement learning model
to be robust, using a critic that is the machine learning model that we trained.

This way we can create a robust job shop scheduling algorithm that benefits
from bothe the efficiency of surrogate measures (and other derived features)
and the accuracy of simulation.

---
### Alternative method of above
Furthermore, this can likely be done online, meaning that while training the
reinforcement algorithm, we can also train the machine learning model, based on
the data that we get for that one. This is likely more complicated.

## Data and/or Expected Results
There will be data available from the company that I will be working with. This
includes a basic factory with a bill of materials, products, machines, and
production orders. Furthermore, there are a benchmarks/data sets available that
are standardised in the field, like [this](http://jobshop.jjvh.nl) collection.

The idea of the study is to find a way to combine the main two methods of
robust job shop scheduling. Hopefully, this results in performant, efficent,
and robust schedules.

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


