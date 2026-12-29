# Time-to-Meltdown: A Survival Analysis Approach to Toddler Meltdowns

In Chapter 8 of ["Grokking Statistics"](https://www.manning.com/books/grokking-statistics), Thomas Nield develops a logistic regression model that relates the probability that his toddler will meltdown to the number of hours without a nap. For 25 days, Nield selected a random time *t* (in the approximate range of zero to 6.3 hours) and, then, *t* hours after the toddler had woken from a nap recorded whether his son had experienced a meltdown in the intervening period. Unsurprisingly, it was more likely that he witnessed a meltdown for larger values of *t*. The imput for the logistic regression classifier is
the time *t* and the ouput is the probability of the binary outcome of a meltdown or no meltdown.

