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
function [y] = FITNESS(xx, name)
if strcmp(name, "Ackley")
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % % -------------------ACKLEY FUNCTION
    % % function [y] = ackley(xx, a, b, c)
    % % INPUTS:
    % %
    % % xx = [x1, x2, ..., xd]
    % % a = constant (optional), with default value 20
    % % b = constant (optional), with default value 0.2
    % % c = constant (optional), with default value 2*pi
    % % %
    a = 20;
    b = 0.2;
    c = 2 * pi;
    d = length(xx);
    sum1 = 0;
    sum2 = 0;
    for ii = 1:d
        xi = xx(ii);
        sum1 = sum1 + xi^2;
        sum2 = sum2 + cos(c*xi);
    end
    term1 = -a * exp(-b*sqrt(sum1/d));
    term2 = -exp(sum2/d);
    y = term1 + term2 + a + exp(1);
elseif strcmp(name, "Griewank")
    % % %  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % % ------------------GRIEWANK FUNCTION
    % % function [y] = griewank(xx)
    % %
    % % INPUT:
    % %
    % % xx = [x1, x2, ..., xd]
    % % % %
    d =  length(xx);
    sum = 0;
    prod = 1;
    for ii = 1:d
        xi = xx(ii);
        sum = sum + xi^2;
        prod = prod * cos(xi/sqrt(ii));
    end
    y = sum/4000 - prod + 1;
elseif strcmp(name, "Rastrigin")
    % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % % --------------------------RASTRIGIN FUNCTION
    % function [y] = rastr(xx)
    % %
    % % INPUT:
    % %
    % xx = [x1, x2, ..., xd]
    % %
    d = length(xx);
    sum = 0;
    for ii = 1:d
        xi = xx(ii);
        sum = sum + (xi^2 - 10*cos(2*pi*xi));
    end
    y = 10*d + sum;
elseif strcmp(name, "Rosenbrock")
    % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % % -------------------------ROSENBROCK FUNCTION
    % function [y] = rosen(xx)
    % %
    % % INPUT:
    % %
    % % xx = [x1, x2, ..., xd]
    % % %
    d = length(xx);
    sum = 0;
    for ii = 1:(d-1)
        xi = xx(ii);
        xnext = xx(ii+1);
        new = 100*(xnext-xi^2)^2 + (xi-1)^2;
        sum = sum + new;
    end
    y = sum;
elseif strcmp(name, "Ellipsoid")
    % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % % -------------------------Ellipsoid FUNCTION
    % function [y] = ellipsoid(xx)
    % % INPUT:
    % %
    % % xx = [x1, x2, ..., xd]
    % % % %
    d = length(xx);
    sum = 0;
    for ii = 1:d
        xi = xx(ii);
        sum = sum + ii * xi^2;
    end
    y = sum;
end
