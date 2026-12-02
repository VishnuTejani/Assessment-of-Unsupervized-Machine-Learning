# Task 1

import statistics as st
x = [20,25,28,30,25,32,35,28,30,25,38,40,80,90,100]
mean = st.mean(x)
median = st.median(x)
print('DELIVERY TIME STATISTICAL REPORT')
for name, value in [('Mean',mean),('Median',median),('Mode',st.mode(x)),('Variance',st.variance(x)),('Standard Deviation',st.stdev(x))]:
    print(f'{name:20}: {value:.2f}')
if abs(mean-median)<=0.5:
    print('Approximately symmetrical')
elif mean>median:
    print('Right skewed: high delivery times pull the mean upward.')
else:
    print('Left skewed: low delivery times pull the mean downward.')
