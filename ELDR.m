classdef ELDR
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
        function obj = ELDR(act, n_in, n_hidden, reg_coef, lb, ub)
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
        function [TrainX1Hidden, TrainX2Hidden, TrainY, ValidXs, ValidYs]...
                = SplitTrainHiddenAndValid(obj, Xs, Ys, valid)
            NumData = size(Xs, 1);
            NumTrain = floor(NumData * (1 - valid));
            %idx = randperm(NumData);
            train_idx = 1:NumTrain;
            valid_idx = (NumTrain+1):NumData;
            TrainXs = Xs(train_idx,:);
            TrainYs = Ys(train_idx);
            % adjescent comparison
            [~, sort_idx] = sort(TrainYs);
            TrainXs = TrainXs(sort_idx,:);
            TrainYs = TrainYs(sort_idx);
            TrainXsHidden = obj.CalcActivation(TrainXs);
            % adjescent comparison
            %TrainX1Hidden = TrainXsHidden(1:(NumTrain-1),:);
            %TrainX2Hidden = TrainXsHidden(2:NumTrain,:);
            %TrainY = sign(TrainYs(2:NumTrain)-TrainYs(1:(NumTrain-1)));
            % best and worst comparison
%             len = fix(0.5 * NumTrain);
%             idx = combvec(1:len, (NumTrain-len):NumTrain)';
%             TrainX1Hidden = TrainXsHidden(idx(:,1),:);
%             TrainX2Hidden = TrainXsHidden(idx(:,2),:);
%             TrainY = sign(TrainYs(idx(:,2))-TrainYs(idx(:,1)));
            
%             TrainY = TrainYs(2:NumTrain)-TrainYs(1:(NumTrain-1));
            % full comparison
            idx = nchoosek(1:NumTrain, 2);
            TrainX1Hidden = TrainXsHidden(idx(:,1),:);
            TrainX2Hidden = TrainXsHidden(idx(:,2),:);
            TrainY = sign(TrainYs(idx(:,2))-TrainYs(idx(:,1)));
            if valid > 0.0
                ValidXs = Xs(valid_idx,:);
                ValidYs = Ys(valid_idx);
            else
                ValidXs = NaN;
                ValidYs = NaN;
            end
        end
        
        function [obj, TrainAcc, TestAcc] = Train(obj, Xs, Ys, valid)
            
            num_data = length(Ys);
            idx = randperm(num_data);
            rXs = Xs(idx, :);
            rYs = Ys(idx);
%             obj.Weights = obj.ScaleX(Xs(1:end-1,:));
            
            [TrainX1H, TrainX2H, TrainY, ValidXs, ValidYs] = obj.SplitTrainHiddenAndValid(rXs, rYs, valid);
            NumHidden = size(obj.Weights, 1);
            H = (TrainX1H - TrainX2H);% / 2.0;
            NumTrain = length(TrainY);
            
            
            if NumHidden > NumTrain
                HH = H * H';
                obj.Beta = H' * ((eye(NumTrain) / obj.C + HH) \ TrainY);
                %P = H * H' * pinv(eye(NumTrain) / obj.C + HH);
%                 obj.Beta = H' * (HH \ TrainY);
            else
                HH = H' * H;
                HY = H' * TrainY;
                obj.Beta = (eye(NumHidden) / obj.C + HH) \ (HY);
                %P = H * pinv(eye(NumTrain) / obj.C + HH)* H';
%                 obj.Beta = HH \ HY;
            end
            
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
            n = size(Xs, 1);
            lose_num = zeros(1, n);

            for i = 1:n
                for j = (i+1):n
                    %H = (Hs(i, :) - Hs(j, :));% / 2.0;
                    %y = H * obj.Beta;
                    y = Fs(i) - Fs(j);
                    if y < 0
                        lose_num(i) = lose_num(i) + 1;
                    else
                        lose_num(j) = lose_num(j) + 1;
                    end
                end
            end
            [~, Idx] = sort(lose_num, 'ascend');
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
            NumData = size(Xs, 1);
            for i = 2:NumData
                %Out = (H(i,:) - H(BestI,:));% / 2.0;
                %Out = Out * obj.Beta;
                Out = F(i) - F(BestI);
                if Out > 0
                    BestI = i;
                end
            end
        end
        function H = CalcActivation(obj, X)
            H = ActivationFunction(obj.ScaleX(X), obj.Act, obj.Weights, obj.Biases);
        end
    end
end