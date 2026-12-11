classdef fELDR
    properties
        Weights;
        Biases;
        Beta;
        Act;
        C;
        LB;
        UB;
    end
    methods
        function obj = fELDR(act, n_in, n_hidden, reg_coef, lb, ub)
            obj.Act = act;
            obj.C = reg_coef;
            obj.LB = lb;
            obj.UB = ub;
            obj.Beta = [];
            obj.Weights = rand(n_hidden, n_in) * 2 - 1;
            if act == "gaussian" || act == "multiquadric"
                obj.Biases = rand(n_hidden, 1);
                
            elseif act == "sigmoid"
                obj.Biases = rand(n_hidden, 1) * 2 - 1;
            else
                obj.Biases = rand(n_hidden, 1);
                
            end
        end
        function X = ScaleX(obj, Xs)
            X = (Xs - obj.LB) ./ (obj.UB - obj.LB) * 2 - 1;
            %X = (Xs - obj.Mean) ./ obj.Std;
        end
        
        function [obj, TrainAcc, TestAcc] = Train(obj, Xs, Ys, valid)
            Ym = repmat(Ys, 1, length(Ys));
            A = Ym < Ym';
            rp = sum(A, 2);
            rm = sum(A, 1)';
            H = obj.CalcActivation(Xs);
            L = size(obj.Weights, 1);
            obj.Beta = (eye(L) / obj.C + H' * (diag(rp+rm) - A - A') * H) \ (H'*(rp-rm));
%             beta = H' * ((eye(size(H, 1)) / obj.C + H * H'*(diag(rp+rm) - A - A')) \ (rp-rm));
            
            %PRESS = sum((TrainY - H*obj.Beta) ./ (1 - diag(P)));
            
            %% Training accuracy
%             NumValid = length(Ys);
%             pred_idx = obj.Argsort(Xs);
%             [~, real_idx] = sort(Ys);
%             pred_rank = zeros(1, NumValid);
%             pred_rank(pred_idx) = 1:NumValid;
%             real_rank = zeros(1, NumValid);
%             real_rank(real_idx) = 1:NumValid;
%             TrainAcc = corr(pred_rank', real_rank', 'Type', 'Kendall');
%             if valid > 0.0
%                 NumValid = length(ValidYs);
%                 pred_idx = obj.Argsort(ValidXs);
%                 [~, real_idx] = sort(ValidYs);
%                 pred_rank = zeros(1, NumValid);
%                 pred_rank(pred_idx) = 1:NumValid;
%                 real_rank = zeros(1, NumValid);
%                 real_rank(real_idx) = 1:NumValid;
%                 TestAcc = corr(pred_rank', real_rank', 'Type', 'Kendall');
%             else
%                 TestAcc = NaN;
%             end
TrainAcc=0; TestAcc=NaN;
            
        end
        function Idx = Argsort(obj, Xs)
            Hs = obj.CalcActivation(Xs);
            Fs = Hs * obj.Beta;
            [~, Idx] = sort(-Fs);
%             n = size(Xs, 1);
%             lose_num = zeros(1, n);
% 
%             for i = 1:n
%                 for j = (i+1):n
%                     %H = (Hs(i, :) - Hs(j, :));% / 2.0;
%                     %y = H * obj.Beta;
%                     y = Fs(i) - Fs(j);
%                     if y < 0
%                         lose_num(i) = lose_num(i) + 1;
%                     else
%                         lose_num(j) = lose_num(j) + 1;
%                     end
%                 end
%             end
%             [~, Idx] = sort(lose_num, 'ascend');
        end
        function Out = Predict(obj, X1, X2)
            H1 = obj.CalcActivation(X1);
            H2 = obj.CalcActivation(X2);
            H = (H1 - H2);% / 2.0;
            Out = sign(H * obj.Beta);
        end
        function Out = Dominate(obj, x1, x2)
            Out = (obj.Predict(x1, x2) >= 0);
        end
        function BestI = Argmin(obj, Xs)
            BestI = 1;
            H = obj.CalcActivation(Xs);
            F = H * obj.Beta;
            [~, BestI] = max(F);
%             NumData = size(Xs, 1);
%             for i = 2:NumData
%                 %Out = (H(i,:) - H(BestI,:));% / 2.0;
%                 %Out = Out * obj.Beta;
%                 Out = F(i) - F(BestI);
%                 if Out > 0
%                     BestI = i;
%                 end
%             end
        end
        function H = CalcActivation(obj, X)
            H = ActivationFunction(obj.ScaleX(X), obj.Act, obj.Weights, obj.Biases);
        end
        function Score = CalcScore(obj, X)
            Score = -obj.CalcActivation(X) * obj.Beta;
        end
    end
end