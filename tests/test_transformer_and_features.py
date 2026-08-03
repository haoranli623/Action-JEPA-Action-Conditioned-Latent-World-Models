from __future__ import annotations
import copy,unittest
import torch
from action_jepa.models import JEPA,SmallConvEncoder,TransformerDynamics
from action_jepa.probes import FeatureSource,extract_window_features,fit_coordinate_probe,fit_collision_probe


def batch(horizon=3):
    g=torch.Generator().manual_seed(9);context=2
    return {"context_observations":torch.rand(3,context,2,32,32,generator=g),"target_observations":torch.rand(3,horizon,2,32,32,generator=g),
      "prediction_actions":torch.rand(3,horizon,2,generator=g),"target_states":torch.rand(3,horizon,2,generator=g),
      "target_valid_mask":torch.ones(3,horizon,dtype=torch.bool),"collisions":torch.zeros(3,context+horizon-1,dtype=torch.bool)}


class TransformerTest(unittest.TestCase):
    def make(self,seed=3):return TransformerDynamics(8,model_width=16,action_embedding_dim=4,num_layers=2,num_heads=4,max_horizon=8,seed=seed)
    def test_shapes_mask_seed_parameter_count_and_action(self):
        first,second=self.make(),self.make();z=torch.randn(2,8);actions=torch.randn(2,4,2)
        self.assertEqual(first.predict_next(z,actions[:,0])[0].shape,(2,8));self.assertEqual(first.rollout(z,actions).predicted_latents.shape,(2,4,8));self.assertGreater(first.num_parameters,0)
        expected=torch.tensor([[False,True,True],[False,False,True],[False,False,False]])
        torch.testing.assert_close(first.causal_mask(3),expected)
        for left,right in zip(first.parameters(),second.parameters()):torch.testing.assert_close(left,right)
        self.assertFalse(torch.equal(first.rollout(z,actions).predicted_latents,first.rollout(z,-actions).predicted_latents))
    def test_future_action_padding_and_teacher_causality(self):
        model=self.make();z=torch.randn(2,8);actions=torch.randn(2,4,2);original=model.rollout(z,actions).predicted_latents
        changed=actions.clone();changed[:,2]+=100;altered=model.rollout(z,changed).predicted_latents;torch.testing.assert_close(original[:,:2],altered[:,:2])
        mask=torch.tensor([[1,1,0,0],[1,1,0,0]],dtype=torch.bool);noisy=actions.clone();noisy[:,2:]=1e6
        torch.testing.assert_close(model.rollout(z,actions,valid_mask=mask).predicted_latents,model.rollout(z,noisy,valid_mask=mask).predicted_latents)
        teacher=torch.randn(2,4,8);a=model.rollout(z,actions,"teacher_forced",teacher).predicted_latents
        b=model.rollout(z,actions,"teacher_forced",teacher+10).predicted_latents;torch.testing.assert_close(a[:,0],b[:,0]);self.assertFalse(torch.equal(a[:,1:],b[:,1:]))


class FeatureExtractionTest(unittest.TestCase):
    def setUp(self):self.model=JEPA(SmallConvEncoder(latent_dim=8,base_channels=4,seed=1),TransformerDynamics(8,model_width=16,action_embedding_dim=4,num_layers=1,num_heads=4,max_horizon=8,seed=2));self.batch=batch()
    def extract(self,source,b=None):return extract_window_features(self.model,b or self.batch,source,(1,2,5),checkpoint="x.pt",split="train",model_name="transformer",seed=1)
    def test_all_sources_metadata_alignment_and_padding(self):
        for source in FeatureSource:
            values=self.extract(source);self.assertIsNone(values[5]);self.assertEqual(values[1].features.shape,(3,8));self.assertEqual(values[1].coordinates.shape,(3,2))
            self.assertEqual(values[1].metadata.feature_source,source.value)
            self.assertEqual(values[1].metadata.inference_valid,source!=FeatureSource.TEACHER_FORCED_PREDICTED)
        padded=copy.deepcopy(self.batch);padded["target_valid_mask"][:,1]=False;self.assertIsNone(self.extract(FeatureSource.RECURRENT_PREDICTED,padded)[2])
    def test_recurrent_future_observation_label_and_action_causality(self):
        original=self.extract(FeatureSource.RECURRENT_PREDICTED)
        changed=copy.deepcopy(self.batch);changed["target_observations"]+=10;changed["target_states"]+=10;changed["collisions"]=~changed["collisions"]
        other=self.extract(FeatureSource.RECURRENT_PREDICTED,changed);torch.testing.assert_close(original[1].features,other[1].features)
        changed=copy.deepcopy(self.batch);changed["prediction_actions"][:,1]+=100;other=self.extract(FeatureSource.RECURRENT_PREDICTED,changed)
        torch.testing.assert_close(original[1].features,other[1].features);self.assertFalse(torch.equal(original[2].features,other[2].features))
    def test_target_extraction_immutable_and_probe_compatible(self):
        before=copy.deepcopy(self.model.target_encoder.state_dict());value=self.extract(FeatureSource.TARGET_OBSERVED)[1]
        for key,tensor in before.items():torch.testing.assert_close(tensor,self.model.target_encoder.state_dict()[key])
        self.assertEqual(fit_coordinate_probe(value.features,value.coordinates,epochs=1).model.in_features,8)
        self.assertEqual(fit_collision_probe(value.features,value.collisions,epochs=1).model.in_features,8)


if __name__=="__main__":unittest.main()
