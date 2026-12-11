%%%*********************************************************************************************************%%%
%% Implementation of A Generation-based Optimal Restart Strategy for Surrogate-assisted SLPSO (GORS-SSLPSO)
%% H. Yu, Y. Tan, C. Sun, J. Zeng, A generation-based optimal restart strategy for surrogate-assisted 
%% social learning particle swarm optimization, Knowledge-Based Systems, (2018).
%%%*********************************************************************************************%%%
%% This paper and this code should be referenced whenever they are used to 
%% generate results for the user's own research. 
%%%*********************************************************************************************%%%
%% This matlab code was written by Haibo Yu
%% Please refer with all questions, comments, bug reports, etc. to tyustyuhaibo@126.com 
% % 
%% test functions' variable domain
function [Xmin, Xmax] = variable_domain(problem)
% 变量上下限
if isstring(problem)
if strcmp(problem, "Ackley")
    Xmin=-32.768;Xmax=32.768;%---Ackley
elseif strcmp(problem, "Griewank")
    Xmin=-600;Xmax=600;%---Griewank
elseif strcmp(problem, "Rastrigin")
    Xmin=-5.12;Xmax=5.12;%---Rastrigins
elseif strcmp(problem, "Rosenbrock")
    Xmin=-2.048;Xmax=2.048;%---Rosenbrock
elseif strcmp(problem, "Ellipsoid")
    Xmin=-5.12;Xmax=5.12;%---Ellipsoid
elseif strcmp(problem, "cec17_func") || strcmp(problem, "cec20_func")
    Xmin=-100;Xmax=100;
end
else
%----------------------------------------------------
%% ************ 2005 CEC Benchmark Function ***********
if (problem>=1 && problem<= 6) || problem==12 || problem==14
Xmin=-100;Xmax=100; % cec05func / 1-6 / 12 / 14 /
elseif problem==7
Xmin=0;Xmax=600; % cec05func 7
elseif problem==8
Xmin=-32;Xmax=32; % cec05func 8
elseif problem==9 || problem==10 || (problem>=15 && problem<=24)
Xmin=-5;Xmax=5;       % cec05func / 9-10 / 15-24 /
elseif problem==11
Xmin=-0.5;Xmax=0.5;	% cec05func 11
elseif problem==13
Xmin=-3;Xmax=1;	% cec05func 13
elseif problem==25
Xmin=-2;Xmax=5;	% cec05func 25
end
%------------------------------------------------------
end
end