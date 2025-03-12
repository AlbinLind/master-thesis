# Thesis Proposal
> [!WARNING]
> This is a draft.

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
> [!NOTE]
> Will be refined and formalised in the final proposal.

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



