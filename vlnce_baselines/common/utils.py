from typing import Any, Dict, List
import torch
import torch.distributed as dist
import numpy as np
import copy
import math

def extract_instruction_tokens(
    observations: List[Dict],
    instruction_sensor_uuid: str,
    tokens_uuid: str = "tokens",
    max_length: int = 512,
    pad_id: int = 0,
):
    """Extracts instruction tokens from an instruction sensor if the tokens
    exist and are in a dict structure."""
    if instruction_sensor_uuid not in observations[0]:
        return observations
    for i in range(len(observations)):
        if (
            isinstance(observations[i][instruction_sensor_uuid], dict)
            and tokens_uuid in observations[i][instruction_sensor_uuid]
        ):
            token = observations[i][instruction_sensor_uuid]["tokens"][:max_length]
            if len(token) < max_length:
                token += [pad_id] * (max_length - len(token))
            observations[i][instruction_sensor_uuid] = token
        else:
            break
    return observations

def gather_list_and_concat(list_of_nums,world_size):
    if not torch.is_tensor(list_of_nums):
        tensor = torch.Tensor(list_of_nums).cuda()
    else:
        if list_of_nums.is_cuda == False:
            tensor = list_of_nums.cuda()
        else:
            tensor = list_of_nums
    gather_t = [torch.ones_like(tensor) for _ in
                range(world_size)]
    dist.all_gather(gather_t, tensor)
    return gather_t

def dis_to_con(path, amount=0.25):
    starts = path[:-1]
    ends = path[1:]
    new_path = [path[0]]
    for s, e in zip(starts,ends):
        vec = np.array(e) - np.array(s)
        ratio = amount/np.linalg.norm(vec[[0,2]])
        unit = vec*ratio
        times = int(1/ratio)
        for i in range(times):
            if i != times - 1:
                location = np.array(new_path[-1])+unit
                new_path.append(location.tolist())
        new_path.append(e)
    
    return new_path

def get_camera_orientations12():
    base_angle_deg = 30
    base_angle_rad = math.pi / 6
    orient_dict = {}
    for k in range(1,12):
        orient_dict[str(base_angle_deg*k)] = [0.0, base_angle_rad*k, 0.0]
    return orient_dict

def create_view_matrix(new_x,new_y, res):
    #ori_matrix:12*12*
    # 初始化一个120x12的矩阵，初始值为0
    view_matrix = np.zeros((120, 12))
    angle_list = np.linspace(0, 2*np.pi, num=120)
    #根据(x,y)计算到中心的距离
    cx = cy = int(144/2)
    dis = np.sqrt((new_x-cx)**2 + (new_y-cy)**2)

    #根据距离计算角度，判断角度在哪个区间并确定120*12中的x'
    ang = np.arcsin(res * (new_x - cx)/dis)
    ang_test = np.arccos(res * (cy - new_y)/dis)

    '''
    # 遍历每个角度（从0到360度，每3度一个步长）
    for i in range(144):#agent:72 
        #根据0-144向量序号转换为矩阵(x,y)序号x为行
        new_x = i // 12
        new_y = i % 12

        #根据(x,y)计算到中心的距离
        cx = cy = int(144/2)
        dis = np.sqrt((new_x-cx)**2 + (new_y-cy)**2)

        #根据距离计算角度，判断角度在哪个区间并确定120*12中的x'
        ang = np.arcsin(res * (new_x - cx)/dis)
        ang_test = np.arccos(res * (cy - new_y)/dis)

        #根据距离计算120*12中的y'
    '''
    
        
        
   